"""Full PhysicsGuidedTransformerLBEBM model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pathlib import Path

from src.models.dynamics_decoder import DynamicsAwareDecoder
from src.models.lb_ebm import LatentBeliefEBM
from src.models.plan_generator import PlanGenerator
from src.models.posterior_encoder import PosteriorEncoder
from src.models.sar_head import SARSearchRegionHead
from src.models.transformer_encoder import SpatiotemporalTransformerEncoder
from src.losses.trajectory_losses import waypoint_targets


class PhysicsGuidedTransformerLBEBM(nn.Module):
    """Research prototype combining Transformer context, LB-EBM latents, planning, and dynamics decoding."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self._cfg = cfg
        dcfg, mcfg = cfg["data"], cfg["model"]
        h = int(mcfg["hidden_dim"])
        zdim = int(mcfg["latent_dim"])
        self.variant = str(mcfg.get("variant", "lb_ebm_full"))
        self.num_samples = int(mcfg["num_samples"])
        self.sample_spread_scale = float(mcfg.get("sample_spread_scale", 1.0))
        self.use_spread_head = bool(mcfg.get("use_spread_head", False))
        # PA1: "leeway_data" uses batch["leeway_baseline"]; "none" uses the last observed position
        # (ablation E-E); "formula" keeps the legacy alpha/beta/gamma baseline.
        self.baseline_mode = str(mcfg.get("baseline_mode", "formula"))
        self.spread_schedule_power = float(mcfg.get("spread_schedule_power", 1.5))
        self.spread_base_xy_scale = float(mcfg.get("spread_base_xy_scale", 0.0))
        self.spread_gain_xy_scale = float(mcfg.get("spread_gain_xy_scale", 1.0))
        self.spread_base_endpoint_scale = float(mcfg.get("spread_base_endpoint_scale", 0.0))
        self.spread_gain_endpoint_scale = float(mcfg.get("spread_gain_endpoint_scale", 1.0))
        self.spread_min_xy_scale = float(mcfg.get("spread_min_xy_scale", 1e-3))
        self.spread_min_endpoint_scale = float(mcfg.get("spread_min_endpoint_scale", 1e-3))
        self.encoder = SpatiotemporalTransformerEncoder(
            dcfg["state_dim"],
            dcfg["env_dim"],
            dcfg["object_dim"],
            h,
            mcfg["transformer_layers"],
            mcfg["transformer_heads"],
            mcfg["transformer_ff_dim"],
            mcfg["dropout"],
        )
        ebm_cfg = cfg.get("ebm", {})
        self.ebm = LatentBeliefEBM(
            zdim,
            h,
            mcfg["ebm_hidden_dim"],
            ebm_cfg.get("langevin_steps", mcfg["langevin_steps"]),
            ebm_cfg.get("langevin_step_size", mcfg["langevin_step_size"]),
            ebm_cfg.get("langevin_noise_scale", mcfg["langevin_noise_scale"]),
            use_cross_attention=bool(mcfg.get("use_cross_attention_ebm", False)),
            num_attn_heads=int(mcfg.get("ebm_attn_heads", 4)),
        )
        self.ebm.latent_clamp = float(ebm_cfg.get("latent_clamp", 5.0))
        self.ebm.gaussian_base = bool(ebm_cfg.get("gaussian_base", False))
        pcfg = cfg.get("posterior", {})
        self.posterior = PosteriorEncoder(
            h,
            mcfg["num_waypoints"],
            zdim,
            int(pcfg.get("hidden_dim", h)),
            future_len=dcfg["future_len"],
            use_future_trajectory_summary=bool(pcfg.get("use_future_trajectory_summary", True)),
        )
        self.gaussian = nn.Linear(h, 2 * zdim)
        self.plan = PlanGenerator(h, zdim, h, mcfg["num_waypoints"])
        pcfg_physics = cfg.get("physics", {})
        leeway_db = None
        if pcfg_physics.get("use_leeway_db", False):
            try:
                from src.physics.leeway_coefficients import LeewayDatabase
                db_path = Path(pcfg_physics.get("leeway_db_path", "../data/leeway_database.json"))
                if not db_path.is_absolute():
                    # Resolve relative to cwd
                    db_path = Path.cwd() / db_path
                if db_path.exists():
                    leeway_db = LeewayDatabase(db_path)
            except Exception:
                pass
        self.decoder = DynamicsAwareDecoder(
            h,
            zdim,
            dcfg["env_dim"],
            h,
            dcfg["future_len"],
            dcfg["dt"],
            residual_step_scale=float(mcfg.get("residual_step_scale", 0.02)),
            use_rk4=bool(pcfg_physics.get("use_rk4", False)),
            leeway_db=leeway_db,
        )
        spread_hidden = int(mcfg.get("spread_head_hidden_dim", h))
        self.spread_head = nn.Sequential(
            nn.Linear(h, spread_hidden),
            nn.GELU(),
            nn.Linear(spread_hidden, 4),
        )
        self.sar_head = SARSearchRegionHead(cfg["evaluation"]["grid_size"], cfg["evaluation"]["contour_levels"])

    def _structured_spread_noise(self, h: torch.Tensor, trajectories: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        if not self.use_spread_head:
            return torch.zeros_like(trajectories), {}
        raw = self.spread_head(h)
        xy_scale = self.spread_base_xy_scale + self.spread_gain_xy_scale * F.softplus(raw[:, 0:2])
        xy_scale = xy_scale.clamp_min(self.spread_min_xy_scale)
        endpoint_scale = self.spread_base_endpoint_scale + self.spread_gain_endpoint_scale * F.softplus(raw[:, 2:4])
        endpoint_scale = endpoint_scale.clamp_min(self.spread_min_endpoint_scale)
        b, k, t, _ = trajectories.shape
        schedule = torch.linspace(0.0, 1.0, t, device=trajectories.device).pow(self.spread_schedule_power)
        schedule = schedule.view(1, 1, t, 1)
        random_walk = torch.randn_like(trajectories) * xy_scale[:, None, None, :]
        random_walk = torch.cumsum(random_walk, dim=2) * schedule
        endpoint_pull = torch.randn(b, k, 1, 2, device=trajectories.device) * endpoint_scale[:, None, None, :]
        endpoint_pull = endpoint_pull * schedule
        diagnostics = {
            "spread_xy_scale_mean": float(xy_scale.mean().detach().cpu()),
            "spread_endpoint_scale_mean": float(endpoint_scale.mean().detach().cpu()),
        }
        return random_walk + endpoint_pull, diagnostics

    def _apply_sample_spread_scale(self, h: torch.Tensor, trajectories: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        spread_diagnostics: dict[str, float] = {}
        if self.sample_spread_scale != 1.0:
            mean_path = trajectories.mean(dim=1, keepdim=True)
            trajectories = mean_path + self.sample_spread_scale * (trajectories - mean_path)
            spread_diagnostics["sample_spread_scale"] = float(self.sample_spread_scale)
        noise, diagnostics = self._structured_spread_noise(h, trajectories)
        if diagnostics:
            spread_diagnostics.update(diagnostics)
            trajectories = trajectories + noise
        if not spread_diagnostics:
            spread_diagnostics["sample_spread_scale"] = float(self.sample_spread_scale)
        return trajectories, spread_diagnostics

    def _add_spread_to_samples(self, h: torch.Tensor, trajectories: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        if not self.use_spread_head and self.sample_spread_scale == 1.0:
            return trajectories, {"sample_spread_scale": 1.0}
        mean_path = trajectories.mean(dim=1, keepdim=True)
        del mean_path
        return self._apply_sample_spread_scale(h, trajectories)

    def sample_latents(self, h: torch.Tensor, num_samples: int, h_seq: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        if self.variant == "deterministic":
            z = torch.zeros(h.shape[0], num_samples, self.ebm.latent_dim, device=h.device)
            return z, self.ebm.energy(z, h, h_seq), {"mean_energy": 0.0, "sampling_time": 0.0}
        if self.variant == "gaussian_latent":
            mean, log_std = self.gaussian(h).chunk(2, dim=-1)
            z = mean[:, None, :] + torch.randn(h.shape[0], num_samples, mean.shape[-1], device=h.device) * log_std.clamp(-4, 3).exp()[:, None, :]
            return z, self.ebm.energy(z, h, h_seq), {"mean_energy": 0.0, "sampling_time": 0.0}
        return self.ebm.sample(h, num_samples, h_seq=h_seq)

    def forward(self, batch: dict[str, torch.Tensor], num_samples: int | None = None) -> dict[str, object]:
        num_samples = num_samples or self.num_samples
        map_features = batch.get("map_sdf")
        h_seq, h = self.encoder(batch["x_past"], batch["e_past"], batch["object_meta"], map_features)
        y_future = batch.get("x_future")
        p_true = batch.get("p_future")
        if p_true is None and y_future is not None:
            p_true = waypoint_targets(y_future, self.plan.num_waypoints)

        baseline_override = self._baseline_override(batch)
        z_samples, energy_samples, diagnostics = self.sample_latents(h, num_samples, h_seq=h_seq)
        p_hat_samples = self.plan(h, z_samples)
        y_hat_samples, baseline = self.decoder(
            h,
            z_samples,
            p_hat_samples,
            batch["e_future"],
            batch["x_past"][:, -1, 0:2],
            batch["object_meta"],
            self.variant,
            baseline_override=baseline_override,
        )
        y_hat_samples, spread_diagnostics = self._add_spread_to_samples(h, y_hat_samples)
        result: dict[str, object] = {
            "h_seq": h_seq,
            "h": h,
            "P_true": p_true,
            "Y_true": y_future,
            "z_samples": z_samples,
            "P_hat_samples": p_hat_samples,
            "Y_hat_samples": y_hat_samples,
            "energy_samples": energy_samples,
            "energies": energy_samples,
            "waypoints": p_hat_samples,
            "trajectories": y_hat_samples,
            "physics_baseline": baseline,
            "diagnostics": {**diagnostics, **spread_diagnostics},
        }
        if y_future is not None and p_true is not None:
            mu_z, logvar_z, z_pos = self.posterior(h, p_true, y_future)
            p_hat_pos = self.plan(h, z_pos.unsqueeze(1)).squeeze(1)
            y_hat_pos, _ = self.decoder(
                h,
                z_pos.unsqueeze(1),
                p_hat_pos.unsqueeze(1),
                batch["e_future"],
                batch["x_past"][:, -1, 0:2],
                batch["object_meta"],
                self.variant,
                baseline_override=baseline_override,
            )
            neg_k = int(self.cfg_get("ebm", "num_negative_samples", num_samples))
            z_neg = self.ebm.negative_sample(h, neg_k, h_seq=h_seq)
            p_hat_neg = self.plan(h, z_neg)
            y_hat_neg, _ = self.decoder(
                h,
                z_neg,
                p_hat_neg,
                batch["e_future"],
                batch["x_past"][:, -1, 0:2],
                batch["object_meta"],
                self.variant,
                baseline_override=baseline_override,
            )
            y_hat_neg, _ = self._add_spread_to_samples(h, y_hat_neg)
            result.update(
                {
                    "mu_z": mu_z,
                    "logvar_z": logvar_z,
                    "z_pos": z_pos,
                    "z_neg": z_neg,
                    "P_hat_pos": p_hat_pos,
                    "Y_hat_pos": y_hat_pos.squeeze(1),
                    "P_hat_neg": p_hat_neg,
                    "Y_hat_neg": y_hat_neg,
                    "energy_pos": self.ebm.energy(z_pos, h, h_seq),
                    "energy_neg": self.ebm.energy(z_neg, h, h_seq),
                }
            )
        return result

    def _baseline_override(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.baseline_mode == "leeway_data":
            if "leeway_baseline" not in batch:
                raise KeyError("baseline_mode=leeway_data requires batch['leeway_baseline'] (PA1 dataset)")
            return batch["leeway_baseline"]
        if self.baseline_mode == "none":
            x_last = batch["x_past"][:, -1, 0:2]
            return x_last[:, None, :].expand(-1, batch["e_future"].shape[1], -1)
        return None

    def cfg_get(self, section: str, key: str, default: object) -> object:
        """Read optional config value while keeping older configs valid."""
        return getattr(self, "_cfg", {}).get(section, {}).get(key, default)
