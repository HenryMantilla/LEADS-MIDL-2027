"""Evaluation-only decoder: frozen signal-teacher latents -> 12-lead waveform.

ImageJEPA measures signal recovery in the teacher's latent space
(``recovery/ccos``). This decoder turns that into a *voltage-level* number
without ever putting a reconstruction loss into image pretraining:

1. Train it once, on MIMIC signals, to invert the **frozen** teacher:
   ``teacher latents -> waveform`` (``pretrain/train_latent_decoder.py``).
   Its score on the teacher's own latents is the **ceiling**: how much of the
   waveform the teacher's representation keeps at all.
2. At ImageJEPA validation, feed it the latents *recovered from the image*
   (``ImageJEPA.recover``) and score the waveform it produces against the
   real signal. The gap to the ceiling is what the image failed to recover.

The decoder never sees an image and never trains during image pretraining,
so it cannot leak image information into the metric. It is deliberately
small (2 transformer layers, width 256) -- it only needs to be good enough to
make the ceiling meaningful, not to be a signal generator.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from model.layers import transformer_encoder


class LatentDecoder(nn.Module):
    def __init__(self, d_latent: int, num_patches: int, patch_size: int, num_leads: int = 12,
                 width: int = 256, depth: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.num_leads, self.patch_size = num_leads, patch_size
        self.config = dict(d_latent=d_latent, num_patches=num_patches, patch_size=patch_size,
                           num_leads=num_leads, width=width, depth=depth, heads=heads)
        self.embed = nn.Linear(d_latent, width)
        self.pos = nn.Parameter(torch.zeros(1, num_patches, width))
        self.mixer = transformer_encoder(width, heads, depth, 4.0, 0.0)  # smooths across patch borders
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, num_leads * patch_size)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """``[B, N, D]`` -> ``[B, leads, N * patch_size]``."""
        h = self.norm(self.mixer(self.embed(latents) + self.pos))
        patches = self.out(h).view(latents.size(0), latents.size(1), self.num_leads, self.patch_size)
        return patches.permute(0, 2, 1, 3).flatten(2)


def waveform_scores(pred: torch.Tensor, true: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-record, per-lead Pearson r and SNR (dB), averaged: ``pred``/``true`` ``[B, leads, L]``.

    Flat leads (zero variance) are excluded from r.
    """
    pred, true = pred.float(), true.float()
    pc, tc = pred - pred.mean(-1, keepdim=True), true - true.mean(-1, keepdim=True)
    denominator = (pc.square().sum(-1) * tc.square().sum(-1)).sqrt()
    valid = denominator > 1e-8
    r = (pc * tc).sum(-1) / denominator.clamp(min=1e-8)
    snr = 10 * torch.log10(true.square().sum(-1).clamp(min=1e-8) / (pred - true).square().sum(-1).clamp(min=1e-8))
    return {"r": r[valid].mean(), "snr_db": snr[valid].mean()}


def decoder_path(signal_checkpoint: str) -> str:
    """Every teacher has its own decoder, next to it: ``best_mimic_jepa_block_<tag>.pt -> latent_decoder_block_<tag>.pt``
    (teachers since 2026-11-18) and ``best_mimic_jepa_anatomical_<tag>.pt -> latent_decoder_<tag>.pt`` (older ones).
    (The first two, ``latent_decoder_multilead.pt`` and ``latent_decoder_wave.pt``, predate the name: pass them by path.)"""
    folder, name = os.path.split(signal_checkpoint)
    return os.path.join(folder, "latent_decoder_" + name.removeprefix("best_mimic_jepa_").removeprefix("anatomical_"))


def load_latent_decoder(signal_checkpoint: str, device: torch.device, path: Optional[str] = None) -> LatentDecoder:
    """The decoder of exactly this teacher (default: ``decoder_path``). A decoder reads only the latents of the teacher
    it was trained on, so a new teacher always needs a new decoder; any other pairing stops here."""
    path = path or decoder_path(signal_checkpoint)
    if not os.path.exists(path):
        raise SystemExit(f"no decoder {path} for this teacher; train it first:\n"
                         f"  python pretrain/train_latent_decoder.py --signal-checkpoint {signal_checkpoint}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if os.path.basename(payload["signal_checkpoint"]) != os.path.basename(signal_checkpoint):
        raise SystemExit(f"{path} was trained for {payload['signal_checkpoint']}, not for {signal_checkpoint}")
    decoder = LatentDecoder(**payload["decoder_config"])
    decoder.load_state_dict(payload["decoder_state"])
    decoder.requires_grad_(False)
    return decoder.to(device).eval()
