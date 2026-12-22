"""Complete mathematical training objective for the SAR LB-EBM model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.losses.calibration_losses import coverage_loss
from src.losses.ensemble_distribution_losses import (
    best_of_k_trajectory_loss,
    density_histogram_loss,
    energy_distance_loss,
    endpoint_geometry_matching_terms,
    final_mean_alignment_loss,
    mmd_trajectory_loss,
    sar_calibration_terms,
    search_area_regularization,
    soft_poc_barrier_terms,
    teacher_cover_radius_terms,
    teacher_endpoint_occupancy_loss,
)
from src.losses.lb_ebm_objective import LBEBMObjective
from src.losses.map_losses import map_feasibility_loss
from src.losses.physics_losses import physics_consistency_loss


class TotalObjectiveLoss(nn.Module):
    """Minimization form of the total objective.

    The theoretical maximization objective is:

        L(theta)
          = E_q[log p_beta(P | z, X)]
          + E_data[log p_gamma(Y | P, X)]
          - KL(q_phi(z|P,X) || p0(z))
          - E_q[C_alpha(z, X)]
          - log Z_alpha(X)

    The implementation minimizes:

        Loss_total
          = lambda_plan * Loss_plan
          + lambda_pred * Loss_pred
          + lambda_kl * KL(q_phi || p0)
          + lambda_ebm * Loss_ebm
          + lambda_phys * Loss_phys
          + lambda_map * Loss_map
          + lambda_calib * Loss_calib

    `log Z_alpha(X)` is intractable, so `Loss_ebm` uses contrastive divergence:
    `mean(E_pos) - mean(E_neg)` plus energy L2 regularization.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        lcfg = cfg.get("loss", {})
        ecfg = cfg.get("ebm", {})
        self.ebm_objective = LBEBMObjective(
            lambda_reg=float(lcfg.get("lambda_energy_reg", 1e-3)),
            detach_negative_samples=bool(ecfg.get("detach_negative_samples", True)),
        )

    @staticmethod
    def kl_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """KL(N(mu,diag(exp(logvar))) || N(0,I)), averaged over batch."""
        return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()

    @staticmethod
    def best_of_k_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per = (pred - target[:, None]).pow(2).mean(dim=(-1, -2))
        return per.min(dim=1).values.mean()

    def forward(self, outputs: dict[str, object], batch: dict[str, torch.Tensor], lb_ebm: nn.Module) -> tuple[torch.Tensor, dict[str, float]]:
        y_true = outputs["Y_true"] if outputs.get("Y_true") is not None else batch["x_future"]
        p_true = outputs["P_true"]
        if p_true is None:
            raise ValueError("P_true is required for TotalObjectiveLoss")
        p_hat_pos = outputs["P_hat_pos"]
        y_hat_pos = outputs["Y_hat_pos"]
        y_hat_samples = outputs["Y_hat_samples"]

        loss_plan = F.mse_loss(p_hat_pos, p_true)
        loss_pred = self.best_of_k_mse(y_hat_samples, y_true)
        loss_pred_pos = F.mse_loss(y_hat_pos, y_true)
        loss_kl = self.kl_standard_normal(outputs["mu_z"], outputs["logvar_z"])
        j_loss, j_diag = self.ebm_objective(
            lb_ebm, outputs["h"], outputs["z_pos"], outputs["z_neg"],
            h_seq=outputs.get("h_seq"),
        )
        loss_energy_reg = torch.as_tensor(j_diag["energy_reg"], device=y_true.device)
        loss_phys = physics_consistency_loss(y_hat_samples, batch["e_future"], batch["object_meta"], self.cfg["data"]["dt"])
        loss_map = map_feasibility_loss(y_hat_samples, self.cfg["data"]["dt"])
        loss_calib = coverage_loss(y_hat_samples, y_true) if self.cfg.get("loss", {}).get("lambda_calib", 0.0) else y_true.new_tensor(0.0)
        loss_bestk_ensemble = y_true.new_tensor(0.0)
        loss_energy_distance = y_true.new_tensor(0.0)
        loss_mmd = y_true.new_tensor(0.0)
        loss_density = y_true.new_tensor(0.0)
        loss_sar_calib = y_true.new_tensor(0.0)
        loss_sar_center = y_true.new_tensor(0.0)
        loss_sar_radius = y_true.new_tensor(0.0)
        loss_sar_containment = y_true.new_tensor(0.0)
        loss_final_center = y_true.new_tensor(0.0)
        loss_area = y_true.new_tensor(0.0)
        loss_endpoint_geometry = y_true.new_tensor(0.0)
        loss_endpoint_center = y_true.new_tensor(0.0)
        loss_endpoint_radius = y_true.new_tensor(0.0)
        loss_endpoint_covariance = y_true.new_tensor(0.0)
        loss_endpoint_anisotropy = y_true.new_tensor(0.0)
        loss_endpoint_direction = y_true.new_tensor(0.0)
        loss_endpoint_occupancy = y_true.new_tensor(0.0)
        loss_soft_poc = y_true.new_tensor(0.0)
        soft_poc_mean = y_true.new_tensor(0.0)
        loss_cover_radius = y_true.new_tensor(0.0)
        loss_cover_radius_under = y_true.new_tensor(0.0)
        loss_cover_radius_over = y_true.new_tensor(0.0)
        teacher_to_pred_radius_ratio = y_true.new_tensor(0.0)
        w = self.cfg.get("loss", {})

        reference_trajectories = batch.get("reference_trajectories")
        if isinstance(reference_trajectories, torch.Tensor):
            loss_bestk_ensemble = best_of_k_trajectory_loss(y_hat_samples, reference_trajectories)
            loss_energy_distance = energy_distance_loss(y_hat_samples, reference_trajectories)
            loss_mmd = mmd_trajectory_loss(y_hat_samples, reference_trajectories)
            loss_density = density_histogram_loss(y_hat_samples, reference_trajectories)
            endpoint_terms = endpoint_geometry_matching_terms(
                y_hat_samples,
                reference_trajectories,
                radius_levels=w.get("endpoint_radius_levels", [0.5, 0.8, 0.95]),
            )
            loss_endpoint_geometry = endpoint_terms["total"]
            loss_endpoint_center = endpoint_terms["center"]
            loss_endpoint_radius = endpoint_terms["radius"]
            loss_endpoint_covariance = endpoint_terms["covariance"]
            loss_endpoint_anisotropy = endpoint_terms["anisotropy"]
            loss_endpoint_direction = endpoint_terms["direction"]
            loss_endpoint_occupancy = teacher_endpoint_occupancy_loss(
                y_hat_samples,
                reference_trajectories,
                bandwidth_ratio=float(w.get("occupancy_bandwidth_ratio", 0.35)),
                min_bandwidth=float(w.get("occupancy_min_bandwidth", 250.0)),
            )
            soft_poc_terms = soft_poc_barrier_terms(
                y_hat_samples,
                reference_trajectories,
                contour_levels=w.get("soft_poc_levels", [0.8, 0.95]),
                soft_temperature_ratio=float(w.get("soft_poc_temperature_ratio", w.get("sar_soft_temperature_ratio", 0.35))),
                level_margin=float(w.get("soft_poc_margin", 0.02)),
                level_weights=w.get("soft_poc_level_weights"),
                time_fractions=w.get("soft_poc_time_fractions", w.get("sar_time_fractions")),
                time_weights=w.get("soft_poc_time_weights", w.get("sar_time_weights")),
            )
            loss_soft_poc = soft_poc_terms["total"]
            soft_poc_mean = soft_poc_terms["soft_poc_mean"]
            cover_radius_terms = teacher_cover_radius_terms(
                y_hat_samples,
                reference_trajectories,
                contour_levels=w.get("cover_radius_levels", w.get("soft_poc_levels", [0.8, 0.95])),
                level_weights=w.get("cover_radius_level_weights", w.get("soft_poc_level_weights")),
                time_fractions=w.get("cover_radius_time_fractions", w.get("soft_poc_time_fractions", w.get("sar_time_fractions"))),
                time_weights=w.get("cover_radius_time_weights", w.get("soft_poc_time_weights", w.get("sar_time_weights"))),
                slack_ratio=float(w.get("cover_radius_slack_ratio", 0.02)),
                oversize_weight=float(w.get("cover_radius_oversize_weight", 0.1)),
            )
            loss_cover_radius = cover_radius_terms["total"]
            loss_cover_radius_under = cover_radius_terms["under"]
            loss_cover_radius_over = cover_radius_terms["over"]
            teacher_to_pred_radius_ratio = cover_radius_terms["teacher_to_pred_radius_ratio"]
            sar_terms = sar_calibration_terms(
                y_hat_samples,
                reference_trajectories,
                self.cfg.get("evaluation", {}).get("contour_levels", [0.5, 0.8, 0.95]),
                soft_temperature_ratio=float(w.get("sar_soft_temperature_ratio", 0.35)),
                center_weight=float(w.get("sar_center_weight", 1.0)),
                radius_weight=float(w.get("sar_radius_weight", 0.75)),
                containment_weight=float(w.get("sar_containment_weight", 2.0)),
                level_weights=w.get("sar_level_weights"),
                undercoverage_weight=float(w.get("sar_undercoverage_weight", 1.0)),
                overcoverage_weight=float(w.get("sar_overcoverage_weight", 0.5)),
                time_fractions=w.get("sar_time_fractions"),
                time_weights=w.get("sar_time_weights"),
            )
            loss_sar_calib = sar_terms["total"]
            loss_sar_center = sar_terms["center"]
            loss_sar_radius = sar_terms["radius"]
            loss_sar_containment = sar_terms["containment"]
            loss_final_center = final_mean_alignment_loss(y_hat_samples, reference_trajectories)
            loss_area = search_area_regularization(
                y_hat_samples,
                reference_trajectories,
                target_level=float(w.get("sar_target_level", 0.8)),
                soft_temperature_ratio=float(w.get("sar_soft_temperature_ratio", 0.35)),
                oversize_margin=float(w.get("sar_oversize_margin", 1.1)),
            )

        point_calib_weight = float(w.get("lambda_point_calib", w.get("lambda_calib", 0.0)))
        sar_calib_weight = float(w.get("lambda_sar_calib", w.get("lambda_calib", 0.0)))
        # Zero-weight terms are left out of the graph: 0 * NaN-gradient would still poison the update
        # (e.g. distance terms between identical samples in the deterministic B3 baseline).
        weighted_terms = [
            (float(w.get("lambda_plan", w.get("lambda_traj", 1.0))), loss_plan),
            (float(w.get("lambda_pred", w.get("lambda_traj", 1.0))), loss_pred),
            (float(w.get("lambda_rec", 0.2)), loss_pred_pos),
            (float(w.get("lambda_kl", 0.01)), loss_kl),
            (float(w.get("lambda_ebm", w.get("lambda_energy", 0.1))), j_loss),
            (float(w.get("lambda_phys", 0.1)), loss_phys),
            (float(w.get("lambda_map", 0.05)), loss_map),
            (point_calib_weight, loss_calib),
            (float(w.get("lambda_bestk", 0.0)), loss_bestk_ensemble),
            (float(w.get("lambda_energy_distance", 0.0)), loss_energy_distance),
            (float(w.get("lambda_mmd", 0.0)), loss_mmd),
            (float(w.get("lambda_density", 0.0)), loss_density),
            (float(w.get("lambda_endpoint_geometry", 0.0)), loss_endpoint_geometry),
            (float(w.get("lambda_endpoint_occupancy", 0.0)), loss_endpoint_occupancy),
            (float(w.get("lambda_soft_poc", 0.0)), loss_soft_poc),
            (float(w.get("lambda_cover_radius", 0.0)), loss_cover_radius),
            (sar_calib_weight, loss_sar_calib),
            (float(w.get("lambda_final_center", 0.0)), loss_final_center),
            (float(w.get("lambda_area", 0.0)), loss_area),
        ]
        total = sum(wt * term for wt, term in weighted_terms if wt != 0.0)
        # One device->host transfer for every logged term instead of one sync per term.
        tensor_terms = {
            "loss_total": total,
            "loss_plan": loss_plan,
            "loss_pred": loss_pred,
            "loss_pred_pos": loss_pred_pos,
            "loss_kl": loss_kl,
            "loss_ebm": j_loss,
            "loss_phys": loss_phys,
            "loss_map": loss_map,
            "loss_calib": loss_calib,
            "loss_bestk_ensemble": loss_bestk_ensemble,
            "loss_energy_distance": loss_energy_distance,
            "loss_mmd": loss_mmd,
            "loss_density": loss_density,
            "loss_endpoint_geometry": loss_endpoint_geometry,
            "loss_endpoint_center": loss_endpoint_center,
            "loss_endpoint_radius": loss_endpoint_radius,
            "loss_endpoint_covariance": loss_endpoint_covariance,
            "loss_endpoint_anisotropy": loss_endpoint_anisotropy,
            "loss_endpoint_direction": loss_endpoint_direction,
            "loss_endpoint_occupancy": loss_endpoint_occupancy,
            "loss_soft_poc": loss_soft_poc,
            "soft_poc_mean": soft_poc_mean,
            "loss_cover_radius": loss_cover_radius,
            "loss_cover_radius_under": loss_cover_radius_under,
            "loss_cover_radius_over": loss_cover_radius_over,
            "teacher_to_pred_radius_ratio": teacher_to_pred_radius_ratio,
            "loss_sar_calib": loss_sar_calib,
            "loss_sar_center": loss_sar_center,
            "loss_sar_radius": loss_sar_radius,
            "loss_sar_containment": loss_sar_containment,
            "loss_final_center": loss_final_center,
            "loss_area": loss_area,
            "kl_mean": loss_kl,
        }
        tensor_values = torch.stack([torch.as_tensor(value, device=total.device).detach().reshape(()) for value in tensor_terms.values()]).cpu().tolist()
        loss_dict = dict(zip(tensor_terms.keys(), tensor_values))
        loss_dict.update({
            "loss_energy_reg": j_diag["energy_reg"],
            "energy_pos_mean": j_diag["energy_pos_mean"],
            "energy_neg_mean": j_diag["energy_neg_mean"],
            "energy_gap": j_diag["energy_gap"],
        })
        return total, loss_dict
