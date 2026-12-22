"""Simplified Lagrangian drift dynamics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from src.physics.leeway_coefficients import LeewayDatabase


def compute_drift_velocity(
    current: torch.Tensor,
    wind: torch.Tensor,
    stokes: torch.Tensor,
    alpha: torch.Tensor | float,
    beta: torch.Tensor | float,
    gamma: torch.Tensor | float,
) -> torch.Tensor:
    """Compute drift velocity with broadcastable coefficients.

    Args:
        current, wind, stokes: tensors with final dimension 2.
        alpha, beta, gamma: broadcastable coefficients.
    """
    if torch.is_tensor(alpha):
        while alpha.ndim < current.ndim:
            alpha = alpha.unsqueeze(-1)
    if torch.is_tensor(beta):
        while beta.ndim < current.ndim:
            beta = beta.unsqueeze(-1)
    if torch.is_tensor(gamma):
        while gamma.ndim < current.ndim:
            gamma = gamma.unsqueeze(-1)
    return alpha * current + beta * wind + gamma * stokes


def integrate_drift_euler(x0: torch.Tensor, velocity_series: torch.Tensor, dt: float) -> torch.Tensor:
    """Euler integrate positions.

    Args:
        x0: [..., 2]
        velocity_series: [..., T, 2]
    Returns:
        positions: [..., T, 2]
    """
    increments = velocity_series * dt
    return x0.unsqueeze(-2) + torch.cumsum(increments, dim=-2)


def integrate_drift_rk4(
    x0: torch.Tensor,
    velocity_fn: Callable[[torch.Tensor, int], torch.Tensor],
    dt: float,
    timesteps: int,
) -> torch.Tensor:
    """Runge-Kutta 4 integration.

    Uses a time-varying velocity function for substantially better accuracy
    than Euler at the same step size.

    Args:
        x0: [..., 2] initial position
        velocity_fn: callable(x[...,2], t_idx:int) → velocity [..., 2]
        dt: time step in seconds
        timesteps: number of steps to integrate
    Returns:
        positions [..., timesteps, 2]
    """
    positions = []
    x = x0.clone()
    for t in range(timesteps):
        k1 = velocity_fn(x, t)
        k2 = velocity_fn(x + 0.5 * dt * k1, t)
        k3 = velocity_fn(x + 0.5 * dt * k2, t)
        k4 = velocity_fn(x + dt * k3, t)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        positions.append(x)
    return torch.stack(positions, dim=-2)


def physics_baseline_future(
    x_last: torch.Tensor,
    e_future: torch.Tensor,
    object_meta: torch.Tensor,
    dt: float,
    use_rk4: bool = False,
    leeway_db: "LeewayDatabase | None" = None,
) -> torch.Tensor:
    """Generate a future physics baseline from last observed position.

    object_meta columns are `[object_type_norm, beta, buoyancy, uncertainty_scale]`.

    Args:
        x_last: [..., 2] last observed position
        e_future: [..., T, env_dim] future environmental forcing
        object_meta: [..., 4] object metadata
        dt: time step in seconds
        use_rk4: use RK4 instead of Euler (more accurate for long horizons)
        leeway_db: optional LeewayDatabase for per-object-type coefficients
    """
    current = e_future[..., 0:2]
    wind = e_future[..., 2:4]
    stokes = e_future[..., 4:6]
    buoyancy = object_meta[..., 2]
    alpha = 0.75 + 0.25 * buoyancy
    gamma = 0.2 + 0.15 * buoyancy

    if leeway_db is not None:
        # Override beta from leeway database using object_type_norm index
        object_type_idx = object_meta[..., 0]
        beta = leeway_db.beta_for_batch(object_type_idx, device=e_future.device)
    else:
        beta = object_meta[..., 1]

    if use_rk4:
        T = e_future.shape[-2]

        def velocity_fn(x: torch.Tensor, t: int) -> torch.Tensor:
            c_t = current[..., t, :]
            w_t = wind[..., t, :]
            s_t = stokes[..., t, :]
            return compute_drift_velocity(c_t, w_t, s_t, alpha, beta, gamma)

        return integrate_drift_rk4(x_last, velocity_fn, dt, T)

    velocity = compute_drift_velocity(current, wind, stokes, alpha, beta, gamma)
    return integrate_drift_euler(x_last, velocity, dt)
