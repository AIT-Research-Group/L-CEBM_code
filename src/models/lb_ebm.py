"""Latent-belief energy-based model."""

from __future__ import annotations

import time

import torch
from torch import nn


class EnergyMLP(nn.Module):
    """Conditional neural energy `E(z, h) -> scalar`."""

    def __init__(self, latent_dim: int, context_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if z.ndim == 3:
            h = h.unsqueeze(1).expand(-1, z.shape[1], -1)
        return self.net(torch.cat([z, h], dim=-1)).squeeze(-1)


class CrossAttentionEnergyNet(nn.Module):
    """Energy network where latent z cross-attends to the full transformer sequence h_seq.

    Instead of conditioning on mean-pooled h only, z [B,K,Z] acts as queries and
    h_seq [B,T,H] as keys/values.  This lets the energy score attend to whichever
    past timesteps are most relevant for evaluating a candidate latent drift path.

    Falls back to EnergyMLP behaviour when h_seq is not provided.
    """

    def __init__(self, latent_dim: int, context_dim: int, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.q_proj = nn.Linear(latent_dim, hidden_dim)
        self.kv_proj = nn.Linear(context_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.fallback = EnergyMLP(latent_dim, context_dim, hidden_dim)

    def forward(self, z: torch.Tensor, h: torch.Tensor, h_seq: torch.Tensor | None = None) -> torch.Tensor:
        """Compute energy.

        Args:
            z: [B,Z] or [B,K,Z]
            h: [B,H] global context (fallback / residual connection)
            h_seq: optional [B,T,H] full transformer sequence
        Returns:
            energy scalar [B] or [B,K]
        """
        if h_seq is None:
            return self.fallback(z, h)
        squeeze = z.ndim == 2
        if squeeze:
            z = z.unsqueeze(1)
        b, k, _ = z.shape
        q = self.q_proj(z)                          # [B,K,hidden]
        kv = self.kv_proj(h_seq)                    # [B,T,hidden]
        # MultiheadAttention requires [B,K,D] query against [B,T,D] key/value
        attn_out, _ = self.attn(q, kv, kv)         # [B,K,hidden]
        h_exp = h.unsqueeze(1).expand(-1, k, -1)   # [B,K,H]
        energy = self.mlp(torch.cat([attn_out, h_exp], dim=-1)).squeeze(-1)  # [B,K]
        return energy.squeeze(1) if squeeze else energy


class LatentBeliefEBM(nn.Module):
    """Conditional LB-EBM with Langevin sampling in latent space."""

    def __init__(
        self,
        latent_dim: int,
        context_dim: int,
        hidden_dim: int,
        num_langevin_steps: int,
        step_size: float,
        noise_scale: float,
        init_std: float = 1.0,
        use_cross_attention: bool = False,
        num_attn_heads: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_langevin_steps = num_langevin_steps
        self.step_size = step_size
        self.noise_scale = noise_scale
        self.init_std = init_std
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.energy_net: nn.Module = CrossAttentionEnergyNet(latent_dim, context_dim, hidden_dim, num_attn_heads)
        else:
            self.energy_net = EnergyMLP(latent_dim, context_dim, hidden_dim)
        self.latent_clamp = 5.0

    def energy(self, z: torch.Tensor, h: torch.Tensor, h_seq: torch.Tensor | None = None) -> torch.Tensor:
        """Return conditional energy C_alpha(z, X).

        Accepts z as `[B,Z]` or `[B,K,Z]`, h as `[B,H]`, h_seq optional `[B,T,H]`.
        Returns `[B]` or `[B,K]`.
        """
        assert z.ndim in (2, 3), "z must be [B,Z] or [B,K,Z]"
        assert h.ndim == 2 and h.shape[0] == z.shape[0], "h must be [B,H] aligned with z"
        if self.use_cross_attention:
            e = self.energy_net(z, h, h_seq)  # type: ignore[call-arg]
        else:
            e = self.energy_net(z, h)
        if getattr(self, "gaussian_base", False):
            # PA1: exponentially tilted Gaussian prior p(z|h) ∝ exp(-f(z,h)) N(z;0,I) (Pang et al. 2020).
            # Sampler and contrastive objective both use this energy, consistent with KL(q || N(0,I)).
            e = e + 0.5 * z.pow(2).sum(dim=-1)
        return e

    def sample_langevin(
        self,
        h: torch.Tensor,
        num_samples: int,
        steps: int | None = None,
        step_size: float | None = None,
        noise_scale: float | None = None,
        detach: bool = True,
        return_diagnostics: bool = False,
        h_seq: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, object]]:
        """Sample negatives from p_alpha(z|X) with Langevin dynamics.

        The chain avoids graph accumulation by default. If `detach=False`, the final
        samples retain only the final tensor relation after the update loop.
        """
        steps = self.num_langevin_steps if steps is None else steps
        step_size = self.step_size if step_size is None else step_size
        noise_scale = self.noise_scale if noise_scale is None else noise_scale
        z = self.init_std * torch.randn(h.shape[0], num_samples, self.latent_dim, device=h.device)
        diagnostics: dict[str, object] = {"step_mean_energy": []}
        with torch.enable_grad():
            h_for_sampling = h.detach()
            h_seq_for_sampling = h_seq.detach() if h_seq is not None else None
            for _ in range(int(steps)):
                z = z.detach().requires_grad_(True)
                energy = self.energy(z, h_for_sampling, h_seq_for_sampling)
                if return_diagnostics:
                    diagnostics["step_mean_energy"].append(float(energy.detach().mean().cpu()))
                e = energy.sum()
                (grad,) = torch.autograd.grad(e, z, create_graph=False, retain_graph=False)
                noise = torch.randn_like(z)
                z = z - 0.5 * step_size * grad + (step_size**0.5) * noise_scale * noise
                z = torch.nan_to_num(z, nan=0.0, posinf=self.latent_clamp, neginf=-self.latent_clamp).clamp(-self.latent_clamp, self.latent_clamp)
        if detach:
            z = z.detach()
        if return_diagnostics:
            return z, diagnostics
        return z

    def negative_sample(self, h: torch.Tensor, num_samples: int, h_seq: torch.Tensor | None = None) -> torch.Tensor:
        """Alias for detached Langevin negative sampling."""
        return self.sample_langevin(h, num_samples, detach=True, h_seq=h_seq)  # type: ignore[return-value]

    def sample(self, h: torch.Tensor, num_samples: int, detach: bool = True, h_seq: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Backward-compatible sampler returning samples, energies, and diagnostics."""
        start = time.perf_counter()
        # Per-step energy diagnostics force a GPU->CPU sync on every Langevin step, so only
        # collect them outside training (eval / figure scripts); training keeps the GPU busy.
        collect_steps = not self.training
        if collect_steps:
            z, diag = self.sample_langevin(h, num_samples, detach=detach, return_diagnostics=True, h_seq=h_seq)  # type: ignore[misc]
        else:
            z = self.sample_langevin(h, num_samples, detach=detach, return_diagnostics=False, h_seq=h_seq)  # type: ignore[assignment]
            diag = {"step_mean_energy": []}
        energies = self.energy(z, h, h_seq)
        stats = {
            "mean_energy": float(energies.detach().mean().cpu()) if collect_steps else 0.0,
            "sampling_time": time.perf_counter() - start,
            "step_mean_energy": diag["step_mean_energy"],
        }
        return z, energies, stats

    def forward(self, h: torch.Tensor, num_samples: int) -> dict[str, torch.Tensor | dict[str, float]]:
        z, energies, stats = self.sample(h, num_samples)
        return {"z_samples": z, "energies": energies, "diagnostics": stats}
