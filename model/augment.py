"""Training-time variation of the colour ECG-Image-Kit pages, on the GPU.

The kit pages (``benchmarks/kit_images.py``) are degraded once, when drawn: wrinkles, creases, rotation, noise and
colour casts on random halves of the pages. ``ColourJitter`` only varies their colour and contrast between epochs.

``ScanAugment`` (gray scan / photo augmentation of our own drawings, applied on the fly) was removed with our renderer
on 2026-11-12; its last version is in git commit 209ec6e.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ColourJitter(nn.Module):
    """``uint8 [B, H, W, 3]`` colour kit pages -> the same, a little different at every step (training only).

    Kit pages are degraded once, when drawn (``benchmarks/kit_images.py``); this only varies them between epochs, in
    the spirit of ECG-Scan's "color and contrast variations": saturation +-20 %, contrast and brightness +-10 %, white
    balance +-5 % per channel. No geometry: the page-to-time mapping stays the drawn one. ``strength`` scales all.
    """

    def __init__(self, strength: float = 1.0) -> None:
        super().__init__()
        self.strength = float(strength)

    @torch.no_grad()
    def forward(self, images: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        if self.strength <= 0:
            return images
        if images.dim() != 4:
            raise ValueError("ColourJitter is for colour pages [B, H, W, 3]; train gray pages with --colour-jitter 0")
        with torch.autocast(device_type=images.device.type, enabled=False):
            s, b = self.strength, images.size(0)
            signed = lambda *shape: torch.rand(*shape, device=images.device, generator=generator) * 2 - 1
            x = images.float() / 255.0
            gray = (x * x.new_tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True)
            x = torch.lerp(gray, x, (1 + 0.2 * s * signed(b)).view(b, 1, 1, 1))               # saturation
            mean = gray.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * (1 + 0.1 * s * signed(b)).view(b, 1, 1, 1) + mean                # contrast
            x = x * (1 + 0.1 * s * signed(b)).view(b, 1, 1, 1)                                # brightness
            x = x * (1 + 0.05 * s * signed(b, 3)).view(b, 1, 1, 3)                            # white balance
            return (x.clamp(0, 1) * 255).round().to(torch.uint8)
