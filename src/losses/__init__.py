"""Loss functions."""

from src.losses.calibration_losses import coverage_loss
from src.losses.ensemble_distribution_losses import (
    best_of_k_trajectory_loss,
    density_histogram_loss,
    energy_distance_loss,
    mmd_trajectory_loss,
    sar_calibration_loss,
    search_area_regularization,
)
from src.losses.energy_losses import PositiveLatentEncoder, contrastive_energy_loss
from src.losses.lb_ebm_objective import LBEBMObjective
from src.losses.map_losses import map_feasibility_loss
from src.losses.physics_losses import physics_consistency_loss
from src.losses.total_objective import TotalObjectiveLoss
from src.losses.trajectory_losses import best_of_k_loss, trajectory_mse, waypoint_mse

__all__ = [
    "PositiveLatentEncoder",
    "LBEBMObjective",
    "TotalObjectiveLoss",
    "best_of_k_loss",
    "best_of_k_trajectory_loss",
    "contrastive_energy_loss",
    "coverage_loss",
    "density_histogram_loss",
    "energy_distance_loss",
    "map_feasibility_loss",
    "mmd_trajectory_loss",
    "physics_consistency_loss",
    "sar_calibration_loss",
    "search_area_regularization",
    "trajectory_mse",
    "waypoint_mse",
]
