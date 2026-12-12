"""Transformer encoder builder shared by PhysioJEPA, ImageJEPA's predictor and the latent decoder."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def transformer_encoder(
    d_model: int, heads: int, depth: int, mlp_ratio: float, dropout: float
) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=heads,
        dim_feedforward=int(d_model * mlp_ratio),
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)


class LocalGlobalEncoder(nn.Module):
    """Alternating attention over time, as VGGT alternates frame-wise and global attention.

    Layers 1, 3, 5, ... are local: a token attends only to tokens at most
    ``window`` patches away in time (window 5 = +-500 ms with 100 ms patches,
    about one beat). Layers 2, 4, 6, ... are global, as in the plain encoder.
    The window is measured on each token's position in the record, so the
    masked student, which sees only scattered context tokens, keeps the same
    temporal neighbourhood as the full-record teacher. Parameter names match
    ``nn.TransformerEncoder`` (``layers.N...``).
    """

    def __init__(self, d_model: int, heads: int, depth: int, mlp_ratio: float, dropout: float, window: int) -> None:
        super().__init__()
        self.layers = transformer_encoder(d_model, heads, depth, mlp_ratio, dropout).layers
        self.heads = heads
        self.window = window

    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x`` ``[B, n, D]``; ``positions`` ``[B, n]`` patch index of each token in the record (None = 0 .. n-1)."""
        if positions is None:
            positions = torch.arange(x.size(1), device=x.device)[None]
        far = (positions[:, :, None] - positions[:, None, :]).abs() > self.window      # True = may not attend
        far = far[0] if far.size(0) == 1 else far.repeat_interleave(self.heads, dim=0)   # [n, n] or [B * heads, n, n]
        for index, layer in enumerate(self.layers):
            x = layer(x, src_mask=far if index % 2 == 0 else None)
        return x
