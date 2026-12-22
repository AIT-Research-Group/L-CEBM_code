"""Training loop for the SAR drift prototype."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.data_sources import build_dataset
from src.data.dataset import move_batch_to_device
from src.losses import TotalObjectiveLoss
from src.training.checkpointing import save_checkpoint
from src.training.evaluate import evaluate_model


class Trainer:
    """End-to-end trainer with validation and checkpointing."""

    def __init__(self, cfg: dict, model: torch.nn.Module, device: torch.device) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.device = device
        self.objective = TotalObjectiveLoss(cfg).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
        self.csv_fields = [
            "epoch",
            "step",
            "split",
            "loss_total",
            "loss_plan",
            "loss_pred",
            "loss_kl",
            "loss_ebm",
            "loss_phys",
            "loss_map",
            "loss_bestk_ensemble",
            "loss_energy_distance",
            "loss_mmd",
            "loss_density",
            "loss_endpoint_geometry",
            "loss_endpoint_center",
            "loss_endpoint_radius",
            "loss_endpoint_covariance",
            "loss_endpoint_anisotropy",
            "loss_endpoint_direction",
            "loss_endpoint_occupancy",
            "loss_soft_poc",
            "soft_poc_mean",
            "loss_cover_radius",
            "loss_cover_radius_under",
            "loss_cover_radius_over",
            "teacher_to_pred_radius_ratio",
            "loss_sar_calib",
            "loss_sar_center",
            "loss_sar_radius",
            "loss_sar_containment",
            "loss_final_center",
            "loss_area",
            "energy_pos_mean",
            "energy_neg_mean",
            "energy_gap",
            "kl_mean",
        ]

    def _loss(self, batch: dict[str, torch.Tensor], out: dict[str, object]) -> tuple[torch.Tensor, dict[str, float]]:
        return self.objective(out, batch, self.model.ebm)

    def _selection_metric(self, val_report: dict[str, object], val_losses: dict[str, float]) -> tuple[float, bool]:
        metric_name = str(self.cfg["training"].get("selection_metric", "minADE@K"))
        metric_mode = str(self.cfg["training"].get("selection_mode", "min")).lower()
        if metric_name in val_report:
            value = float(val_report[metric_name])
        elif metric_name in val_losses:
            value = float(val_losses[metric_name])
        elif metric_name.startswith("val_") and metric_name[4:] in val_losses:
            value = float(val_losses[metric_name[4:]])
        else:
            raise KeyError(f"Unknown selection metric: {metric_name}")
        maximize = metric_mode == "max"
        score = -value if maximize else value
        return score, maximize

    def _append_csv(self, path: Path, epoch: int, step: int, split: str, vals: dict[str, float]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_fields)
            if not exists:
                writer.writeheader()
            row = {field: vals.get(field, "") for field in self.csv_fields}
            row.update({"epoch": epoch, "step": step, "split": split})
            writer.writerow(row)

    def _cache_dataset_on_device(self, dataset) -> list[dict[str, object]]:
        """Materialize every item of a small dataset directly on the training device.

        Ensemble splits here are a few dozen cases, so keeping them resident on the GPU
        removes the per-step host->device copy (incl. [T, G, G] probability grids).
        """
        return [move_batch_to_device(dataset[i], self.device) for i in range(len(dataset))]

    def _device_batches(self, items: list[dict[str, object]], batch_size: int, shuffle: bool, weights: torch.Tensor | None = None):
        """Yield collated batches from device-resident items (replacement for DataLoader)."""
        from torch.utils.data import default_collate

        n = len(items)
        if weights is not None:
            order = torch.multinomial(weights, num_samples=n, replacement=True).tolist()
        elif shuffle:
            order = torch.randperm(n).tolist()
        else:
            order = list(range(n))
        for start in range(0, n, batch_size):
            yield default_collate([items[i] for i in order[start:start + batch_size]])

    def _build_train_loader(self, dataset) -> DataLoader:
        batch_size = self.cfg["training"]["batch_size"]
        real_weight = float(self.cfg["training"].get("real_case_weight", 1.0))
        fallback_weight = float(self.cfg["training"].get("fallback_case_weight", 1.0))
        metadata = getattr(dataset, "items", {}).get("metadata_json")
        pin = self.device.type == "cuda"
        if metadata is None or (real_weight == 1.0 and fallback_weight == 1.0):
            return DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=pin)
        weights = []
        for raw_meta in metadata:
            try:
                meta = json.loads(str(raw_meta))
            except json.JSONDecodeError:
                meta = {}
            run_mode = str(meta.get("run_mode", "unknown")).strip()
            if run_mode == "real_opendrift":
                weights.append(real_weight)
            elif run_mode == "local_fallback":
                weights.append(fallback_weight)
            else:
                weights.append(1.0)
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=pin)

    @torch.no_grad()
    def _validation_objective(self, loader: DataLoader, epoch: int, log_path: Path) -> dict[str, float]:
        self.model.eval()
        sums: dict[str, float] = {}
        n = 0
        for step, batch in enumerate(loader, start=1):
            batch = move_batch_to_device(batch, self.device)
            out = self.model(batch)
            _, vals = self._loss(batch, out)
            b = batch["x_future"].shape[0]
            for key, val in vals.items():
                sums[key] = sums.get(key, 0.0) + val * b
            n += b
        avg = {key: val / max(n, 1) for key, val in sums.items()}
        self._append_csv(log_path, epoch, 0, "val", avg)
        return avg

    def fit(self) -> dict[str, list[float]]:
        train_ds = build_dataset(self.cfg, "train")
        val_ds = build_dataset(self.cfg, "val")
        train_loader = self._build_train_loader(train_ds)
        val_loader = DataLoader(val_ds, batch_size=self.cfg["training"]["batch_size"], shuffle=False)
        cache_on_device = bool(self.cfg["training"].get("cache_dataset_on_device", False)) and self.device.type == "cuda"
        if cache_on_device:
            train_items = self._cache_dataset_on_device(train_ds)
            sampler = getattr(train_loader, "sampler", None)
            sample_weights = sampler.weights.float() if isinstance(sampler, WeightedRandomSampler) else None
            batch_size = int(self.cfg["training"]["batch_size"])
        save_dir = Path(self.cfg["training"]["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        log_dir = Path(self.cfg["training"].get("log_dir", save_dir / "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        train_log = log_dir / "train_losses.csv"
        val_log = log_dir / "val_losses.csv"
        history: dict[str, list[float]] = {"train_loss": [], "val_minADE@K": []}
        best = float("inf")
        for epoch in range(1, int(self.cfg["training"]["epochs"]) + 1):
            self.model.train()
            total = 0.0
            epoch_batches = self._device_batches(train_items, batch_size, True, sample_weights) if cache_on_device else train_loader
            pbar = tqdm(epoch_batches, desc=f"epoch {epoch}", leave=False, total=len(train_loader))
            diverged = False
            for step, batch in enumerate(pbar, start=1):
                batch = move_batch_to_device(batch, self.device)
                self.optimizer.zero_grad(set_to_none=True)
                out = self.model(batch)
                loss, vals = self._loss(batch, out)
                if torch.isnan(loss):
                    print(f"\n[FAIL] NaN loss detected at epoch {epoch}, step {step}. Training diverged. Stopping.")
                    diverged = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"]["grad_clip"])
                self.optimizer.step()
                total += vals["loss_total"] * batch["x_future"].shape[0]
                self._append_csv(train_log, epoch, step, "train", vals)
                pbar.set_postfix(loss=f"{vals['loss_total']:.3f}", ebm=f"{vals['loss_ebm']:.3f}")
            if diverged:
                break
            avg_loss = total / len(train_ds)
            val_losses = self._validation_objective(val_loader, epoch, val_log)
            val_report = evaluate_model(self.model, val_loader, self.device, self.cfg["evaluation"]["contour_levels"])
            val_score, _ = self._selection_metric(val_report, val_losses)
            history.setdefault("val_selection_score", []).append(float(val_score))
            history["train_loss"].append(avg_loss)
            history["val_minADE@K"].append(float(val_report["minADE@K"]))
            for key, val in val_losses.items():
                history.setdefault(f"val_{key}", []).append(val)
            save_checkpoint(save_dir / "last.pt", self.model, self.optimizer, self.cfg, {"epoch": epoch, "history": history})
            if val_score < best:
                best = val_score
                save_checkpoint(save_dir / "best.pt", self.model, self.optimizer, self.cfg, {"epoch": epoch, "history": history})
        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log_summary = {
            "epochs_completed": int(self.cfg["training"]["epochs"]),
            "selection_metric": str(self.cfg["training"].get("selection_metric", "minADE@K")),
            "selection_mode": str(self.cfg["training"].get("selection_mode", "min")),
            "best_val_selection_score": min(history.get("val_selection_score", [float("inf")])),
            "final_train_loss": history.get("train_loss", [None])[-1],
            "final_val_minADE@K": history.get("val_minADE@K", [None])[-1],
        }
        (log_dir / "log_summary.json").write_text(json.dumps(log_summary, indent=2), encoding="utf-8")
        return history
