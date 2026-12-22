"""Spatiotemporal Transformer encoder."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Classic sinusoidal positional encoding for `[B, T, D]` tensors."""

    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]]


class SpatiotemporalTransformerEncoder(nn.Module):
    """Encode past state, forcing, object metadata, and optional map features.

    Inputs:
        x_past: `[B, T, state_dim]`
        e_past: `[B, T, env_dim]`
        object_meta: `[B, object_dim]`
        map_features: optional `[B, map_dim]`
    Outputs:
        context sequence `[B, T, hidden_dim]`, global context `[B, hidden_dim]`
    """

    def __init__(
        self,
        state_dim: int,
        env_dim: int,
        object_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
        map_dim: int = 1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(state_dim + env_dim, hidden_dim)
        self.object_proj = nn.Linear(object_dim, hidden_dim)
        self.map_proj = nn.Linear(map_dim, hidden_dim)
        self.pos = SinusoidalPositionalEncoding(hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x_past: torch.Tensor,
        e_past: torch.Tensor,
        object_meta: torch.Tensor,
        map_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert x_past.ndim == 3 and e_past.ndim == 3, "x_past/e_past must be [B,T,D]"
        x = self.input_proj(torch.cat([x_past, e_past], dim=-1))
        cond = self.object_proj(object_meta).unsqueeze(1)
        if map_features is not None:
            cond = cond + self.map_proj(map_features).unsqueeze(1)
        h_seq = self.encoder(self.pos(x + cond))
        h_seq = self.norm(h_seq)
        return h_seq, h_seq.mean(dim=1)

