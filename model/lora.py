"""Minimal LoRA (Hu et al., 2022) for adapting a pretrained ViT to ECG images."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """``base(x) + (alpha / rank) * B(A(x))`` with ``base`` frozen and ``B`` zero-initialised,
    so the wrapped layer starts out exactly equal to the pretrained one."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale


def apply_lora(module: nn.Module, rank: int, alpha: float, targets: Sequence[str] = ("qkv", "proj", "fc1", "fc2")) -> int:
    """Wrap every ``nn.Linear`` child named in ``targets`` (recursively); return how many."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank, alpha))
            count += 1
        else:
            count += apply_lora(child, rank, alpha, targets)
    return count
