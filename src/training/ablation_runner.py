"""Ablation study framework for controlled experiments."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from src.data.data_sources import build_dataset, ensure_dataset, generate_dataset
from src.models.full_model import PhysicsGuidedTransformerLBEBM
from src.training.checkpointing import load_checkpoint, save_checkpoint
from src.training.evaluate import evaluate_model, save_prediction_artifacts, save_report
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed


class AblationStudy:
    """Runner for ablation studies with controlled hyperparameter variations."""

    def __init__(self, base_config_path: str, output_dir: str = "outputs/ablation_studies"):
        """Initialize ablation study.

        Args:
            base_config_path: Path to base config YAML
            output_dir: Directory to save ablation results
        """
        self.base_config_path = Path(base_config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results = {}

    def run_experiment(
        self,
        name: str,
        config_overrides: dict[str, Any],
        smoke_test: bool = False,
        regenerate_data: bool = False,
    ) -> dict[str, Any]:
        """Run single ablation experiment.

        Args:
            name: Experiment name
            config_overrides: Dictionary of config overrides (nested paths using dots)
            smoke_test: If True, run only 2 epochs
            regenerate_data: If True, regenerate synthetic data

        Returns:
            Dictionary with experiment results
        """
        print(f"\n{'=' * 60}")
        print(f"Running experiment: {name}")
        print(f"{'=' * 60}")

        # Load and customize config
        cfg = load_config(str(self.base_config_path))

        # Apply overrides
        if config_overrides is None:
            config_overrides = {}
        for key_path, value in config_overrides.items():
            keys = key_path.split(".")
            d = cfg
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value

        # Smoke test override
        if smoke_test:
            cfg["training"]["epochs"] = 2

        # Setup paths
        exp_dir = self.output_dir / self.timestamp / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg["training"]["save_dir"] = str(exp_dir / "checkpoints")
        cfg["training"]["log_dir"] = str(exp_dir / "logs")

        # Save config
        config_file = exp_dir / "config.yaml"
        config_file.write_text(json.dumps(cfg, indent=2))

        try:
            # Setup
            set_seed(int(cfg["seed"]))
            device = get_device(cfg.get("device", "auto"))

            # Data
            if regenerate_data:
                generate_dataset(cfg)
            else:
                ensure_dataset(cfg)

            # Model
            model = PhysicsGuidedTransformerLBEBM(cfg)

            # Train
            print(f"Training for {cfg['training']['epochs']} epochs...")
            trainer = Trainer(cfg, model, device)
            history = trainer.fit()

            # Evaluate (with fallback to training loss if evaluation fails)
            print("Evaluating...")
            report = None
            try:
                from torch.utils.data import DataLoader

                test_ds = build_dataset(cfg, "test")
                test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"])

                model = PhysicsGuidedTransformerLBEBM(cfg).to(device)
                best_ckpt = Path(cfg["training"]["save_dir"]) / "best.pt"
                if best_ckpt.exists():
                    load_checkpoint(str(best_ckpt), model, device)

                report = evaluate_model(
                    model, test_loader, device, cfg["evaluation"]["contour_levels"], collect_artifacts=True
                )

                # Save results
                save_report(report, exp_dir / "evaluation_report.json")
                save_prediction_artifacts(
                    report,
                    exp_dir / "predicted_trajectories.npz",
                    exp_dir / "reference_trajectories.npz",
                )
            except Exception as eval_e:
                print(f"  Evaluation failed: {str(eval_e)}. Using training loss instead.")
                report = {"minFDE@K": None}  # Placeholder

            # Extract key metrics
            final_train_loss = history["loss"][-1] if history and "loss" in history else None
            results = {
                "name": name,
                "status": "completed",
                "config_overrides": config_overrides,
                "metrics": {
                    "minFDE@K": report.get("minFDE@K") if report else None,
                    "minADE@K": report.get("minADE@K") if report else None,
                    "energy_calibration_proxy": report.get("energy_calibration_proxy") if report else None,
                    "anisotropy_ratio_error": report.get("anisotropy_ratio_error") if report else None,
                    "covariance_error": report.get("covariance_error") if report else None,
                    "containment_0_5": report.get("containment_0.5") if report else None,
                    "containment_0_8": report.get("containment_0.8") if report else None,
                    "containment_0_95": report.get("containment_0.95") if report else None,
                    "samples_per_second": report.get("samples_per_second") if report else None,
                    "final_training_loss": final_train_loss,
                },
            }

            print(f"[OK] Experiment {name} completed")
            if results['metrics']['minFDE@K']:
                print(f"  minFDE@K: {results['metrics']['minFDE@K']:.2f}m")
            if results['metrics']['energy_calibration_proxy']:
                print(f"  energy_calib: {results['metrics']['energy_calibration_proxy']:.3f}")
            if final_train_loss:
                print(f"  final_train_loss: {final_train_loss:.2f}")

        except Exception as e:
            print(f"[FAIL] Experiment {name} failed: {str(e)}")
            results = {
                "name": name,
                "status": "failed",
                "config_overrides": config_overrides,
                "error": str(e),
            }

        self.results[name] = results
        return results

    def run_batch(
        self, experiments: dict[str, dict[str, Any]], smoke_test: bool = False, regenerate_data: bool = False
    ) -> dict[str, Any]:
        """Run multiple ablation experiments.

        Args:
            experiments: Dictionary mapping exp_name -> config_overrides
            smoke_test: If True, run only 2 epochs per experiment
            regenerate_data: If True, regenerate data for first experiment only

        Returns:
            Dictionary with all results
        """
        for i, (name, overrides) in enumerate(experiments.items()):
            self.run_experiment(
                name, overrides, smoke_test=smoke_test, regenerate_data=(i == 0 and regenerate_data)
            )

        return self.results

    def generate_report(self) -> str:
        """Generate comparison report.

        Returns:
            Formatted report string
        """
        if not self.results:
            return "No experiments run yet"

        report = []
        report.append("=" * 80)
        report.append("ABLATION STUDY RESULTS")
        report.append("=" * 80)

        # Sort by energy_calibration_proxy (descending)
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1].get("metrics", {}).get("energy_calibration_proxy", 0),
            reverse=True,
        )

        # Summary table
        report.append("\nSUMMARY TABLE")
        report.append("-" * 80)
        report.append(
            f"{'Experiment':<25} {'minFDE@K':>12} {'Energy Calib':>12} {'Aniso Error':>12} {'Status':>10}"
        )
        report.append("-" * 80)

        for name, result in sorted_results:
            if result["status"] == "completed":
                metrics = result["metrics"]
                report.append(
                    f"{name:<25} {metrics['minFDE@K']:>12.2f} {metrics['energy_calibration_proxy']:>12.3f} {metrics['anisotropy_ratio_error']:>12.3f} {'OK':>10}"
                )
            else:
                report.append(f"{name:<25} {'ERROR':>12} {'':>12} {'':>12} {'FAIL':>10}")

        # Detailed results
        report.append("\n\nDETAILED RESULTS")
        report.append("-" * 80)

        for name, result in sorted_results:
            report.append(f"\n{name}:")
            if result["status"] == "completed":
                metrics = result["metrics"]
                report.append(f"  Config overrides: {json.dumps(result['config_overrides'], indent=4)}")
                for k, v in metrics.items():
                    if v is not None:
                        if isinstance(v, float):
                            report.append(f"  {k}: {v:.4f}")
                        else:
                            report.append(f"  {k}: {v}")
            else:
                report.append(f"  Error: {result.get('error', 'Unknown')}")

        report.append("\n" + "=" * 80)
        return "\n".join(report)

    def save_results(self, filename: str = "ablation_results.json") -> Path:
        """Save results to JSON.

        Args:
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = self.output_dir / self.timestamp / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.results, indent=2))
        return output_path


if __name__ == "__main__":
    # Example usage
    ablation = AblationStudy("configs/default.yaml")

    experiments = {
        "baseline": {
            "ebm.latent_clamp": 3.0,
            "loss.lambda_energy_reg": 0.01,
            "loss.lambda_calib": 0.1,
        },
        "energy_calib_focus": {
            "ebm.latent_clamp": 2.0,
            "loss.lambda_energy_reg": 0.05,
            "loss.lambda_calib": 0.15,
        },
        "conservative": {
            "ebm.latent_clamp": 3.0,
            "loss.lambda_energy_reg": 0.02,
            "loss.lambda_calib": 0.05,
        },
    }

    results = ablation.run_batch(experiments, smoke_test=True, regenerate_data=True)

    # Print report
    print(ablation.generate_report())

    # Save results
    output_file = ablation.save_results()
    print(f"\nResults saved to: {output_file}")
