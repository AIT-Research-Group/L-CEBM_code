"""Dedicated LB-EBM objective J(alpha)."""

from __future__ import annotations

import torch
from torch import nn


class LBEBMObjective(nn.Module):
    """Implements the LB-EBM contrastive objective J(alpha).

    Mathematical gradient:

        grad_alpha J(alpha)
          = E_q[grad_alpha C_alpha(z, X)]
            - E_palpha[grad_alpha C_alpha(z, X)]

    Practical minimization loss:

        J_loss = mean(C_alpha(z_pos, h)) - mean(C_alpha(z_neg, h))
                 + lambda_reg * 0.5 * mean(C_pos^2 + C_neg^2)

    With gradient descent, the first term lowers positive posterior energies and
    the negative sign raises energies of Langevin samples from the current model.
    """

    def __init__(self, lambda_reg: float = 1e-3, detach_negative_samples: bool = True) -> None:
        super().__init__()
        self.lambda_reg = lambda_reg
        self.detach_negative_samples = detach_negative_samples

    def forward(
        self,
        lb_ebm: nn.Module,
        h: torch.Tensor,
        z_pos: torch.Tensor,
        z_neg: torch.Tensor,
        h_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Score positives and negatives with the sampler's conditioning.

        ``h_seq`` has shape [B, H, context_dim] and is required when the
        energy model uses cross-attention. It remains attached so the
        contrastive loss can train both attention and the context encoder.
        """
        if getattr(lb_ebm, "use_cross_attention", False) and h_seq is None:
            raise ValueError("Cross-attention energy training requires h_seq from the encoder.")
        if self.detach_negative_samples:
            z_neg = z_neg.detach()
        e_pos = lb_ebm.energy(z_pos, h, h_seq)
        e_neg = lb_ebm.energy(z_neg, h, h_seq)
        energy_reg = 0.5 * (e_pos.pow(2).mean() + e_neg.pow(2).mean())
        j_loss = e_pos.mean() - e_neg.mean() + self.lambda_reg * energy_reg
        # Single device->host transfer for all diagnostics (avoids four separate GPU syncs).
        j_val, pos_mean, neg_mean, reg_val = torch.stack([j_loss, e_pos.mean(), e_neg.mean(), energy_reg]).detach().cpu().tolist()
        return j_loss, {
            "j_loss": j_val,
            "energy_pos_mean": pos_mean,
            "energy_neg_mean": neg_mean,
            "energy_gap": neg_mean - pos_mean,
            "energy_reg": reg_val,
        }

