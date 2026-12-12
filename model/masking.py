"""Random multi-block masking for the signal JEPA, plus token helpers.

``BlockMasker`` hides ``round(num_patches * mask_ratio)`` time patches per record, across all leads at once.
Each patch gets a uniform random score, smoothed over ``block_width`` patches so high scores cluster; the
highest-scoring patches are hidden. In 1-D this gives contiguous blocks (about 8 blocks of median 7 patches at
ratio 0.7). The budget is the same for every record, which keeps the batch rectangular.

Anatomical masking (picked P / QRS / T segments first, these blocks for the rest) was removed on 2026-11-18: at
ratio 0.7 it tied these blocks. With no fiducials it drew exactly these masks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskDraw(NamedTuple):
    context: torch.Tensor  # [B, num_patches - num_masked] patch indices
    target: torch.Tensor   # [B, num_masked] patch indices


class BlockMasker(nn.Module):
    def __init__(self, num_patches: int, mask_ratio: float, block_width: int = 7) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.num_masked = min(num_patches - 1, max(1, int(round(num_patches * mask_ratio))))
        self.register_buffer("kernel", torch.full((1, 1, block_width), 1.0 / block_width), persistent=False)

    def forward(self, batch_size: int, device: torch.device, generator: Optional[torch.Generator] = None) -> MaskDraw:
        noise = torch.rand(batch_size, self.num_patches, device=device, generator=generator)
        score = F.conv1d(noise.unsqueeze(1), self.kernel, padding=self.kernel.size(-1) // 2).squeeze(1)
        order = torch.argsort(score, dim=1, descending=True)
        return MaskDraw(order[:, self.num_masked :], order[:, : self.num_masked])


@lru_cache(maxsize=32)
def _isolation_mask(num_context: int, num_target: int, device: torch.device) -> torch.Tensor:
    total = num_context + num_target
    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    mask[num_context:, num_context:] = ~torch.eye(num_target, dtype=torch.bool, device=device)
    return mask


def isolated_target_mask(num_context: int, num_target: int, device: torch.device) -> torch.Tensor:
    """Predictor attention mask: target queries see the context and themselves, not each other.

    Same rule as ``PhysioJEPA._predictor_attn_mask``: a query that could read
    its neighbours would copy their predictions instead of inferring its own.
    """
    return _isolation_mask(num_context, num_target, device)


def gather_tokens(tokens: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``tokens [B, N, D]``, ``index [B, n]`` -> ``[B, n, D]``."""
    return torch.gather(tokens, 1, index.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
