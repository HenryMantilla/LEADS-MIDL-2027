"""Synthetic ECG artifacts for pretraining: the student sees a noisy ECG, the EMA teacher the clean one.

JEPA predicts latents, not samples, so noise can go into the student's input
alone: the predictor must then reach the *clean* teacher latents from a noisy
context, and the encoder learns to read through the artifact. Nothing is
denoised in signal space.

Four artifact families, each built on the GPU for the whole batch, in mV:

* baseline wander (breathing, sweat, slow electrode drift): band 0.05-0.6 Hz,
  two sources mixed into the 12 leads (breathing moves all leads together);
* electrode motion (patient movement): band 0.5-15 Hz in 1-3 bursts of
  0.2-2 s, plus an electrode "pop" (a step that decays over 0.2-1 s) on a
  random subset of leads;
* muscle (EMG): band 20-150 Hz, per lead, with a slowly varying envelope;
* power line: 50 or 60 Hz, small.

Each ECG is noised with probability ``p``; each family is on with probability
1/2 (at least one), the families are mixed with random weights, and the sum
is scaled to an SNR drawn uniformly from ``snr_db`` (signal power = mean square
of the median-centred record over all leads). The benchmark tests with *real*
noise (MIT-BIH NSTDB, ``datasets/nstdb.py``), never these synthetic shapes.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

FAMILIES = ("wander", "motion", "muscle", "powerline")


def _band_noise(shape, low: float, high: float, rate: int, device) -> torch.Tensor:
    """White noise restricted to [low, high] Hz along the last axis, unit RMS."""
    length = shape[-1]
    spectrum = torch.fft.rfft(torch.randn(shape, device=device), dim=-1)
    freqs = torch.fft.rfftfreq(length, 1.0 / rate).to(device)
    spectrum = spectrum * ((freqs >= low) & (freqs <= high))
    out = torch.fft.irfft(spectrum, n=length, dim=-1)
    return out / out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)


def _unit(x: torch.Tensor) -> torch.Tensor:
    """Unit RMS per ECG (over leads and time)."""
    return x / x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)


class ECGArtifacts(nn.Module):
    def __init__(self, p: float = 0.75, snr_db: Tuple[float, float] = (0.0, 24.0), sampling_rate: int = 500) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0 or snr_db[0] > snr_db[1]:
            raise ValueError("ECGArtifacts: p must be in [0, 1] and snr_db = (min, max).")
        self.p, self.snr_db, self.rate = p, snr_db, sampling_rate

    def _wander(self, b: int, c: int, n: int, device) -> torch.Tensor:
        sources = _band_noise((b, 2, n), 0.05, 0.6, self.rate, device)
        return torch.einsum("bcs,bsn->bcn", torch.randn(b, c, 2, device=device), sources)

    def _motion(self, b: int, c: int, n: int, device) -> torch.Tensor:
        t = torch.arange(n, device=device).float() / self.rate
        bursts = torch.zeros(b, 1, n, device=device)
        for _ in range(3):   # up to 3 bursts with smooth (raised-cosine) edges
            on = (torch.rand(b, 1, 1, device=device) < 0.7).float()
            centre = torch.rand(b, 1, 1, device=device) * t[-1]
            width = 0.2 + 1.8 * torch.rand(b, 1, 1, device=device)
            inside = ((t - centre).abs() < width / 2).float()
            bursts = bursts + on * inside * 0.5 * (1 + torch.cos(2 * math.pi * (t - centre) / width))
        motion = _band_noise((b, c, n), 0.5, 15.0, self.rate, device) * bursts
        leads = (torch.rand(b, c, 1, device=device) < 0.4).float() * torch.randn(b, c, 1, device=device)
        start = torch.rand(b, 1, 1, device=device) * t[-1]
        tau = 0.2 + 0.8 * torch.rand(b, 1, 1, device=device)
        pop = torch.where(t >= start, torch.exp(-(t - start).clamp_min(0) / tau), torch.zeros_like(t)) * leads
        return _unit(motion) + 2.0 * _unit(pop) * (torch.rand(b, 1, 1, device=device) < 0.5).float()

    def _muscle(self, b: int, c: int, n: int, device) -> torch.Tensor:
        envelope = 0.3 + _band_noise((b, c, n), 0.1, 2.0, self.rate, device).abs()
        return _band_noise((b, c, n), 20.0, 150.0, self.rate, device) * envelope

    def _powerline(self, b: int, c: int, n: int, device) -> torch.Tensor:
        t = torch.arange(n, device=device).float() / self.rate
        freq = torch.where(torch.rand(b, 1, 1, device=device) < 0.5, 50.0, 60.0)
        phase = 2 * math.pi * torch.rand(b, c, 1, device=device)
        return torch.rand(b, c, 1, device=device) * torch.sin(2 * math.pi * freq * t + phase)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``[B, leads, L]`` in mV -> noisy copy (the clean ``x`` is left for the teacher)."""
        b, c, n = x.shape
        device = x.device
        x = x.float()
        on = torch.rand(b, len(FAMILIES), device=device) < 0.5
        none = ~on.any(dim=1)
        on[none, torch.randint(len(FAMILIES), (int(none.sum()),), device=device)] = True
        weights = on.float() * (0.2 + 0.8 * torch.rand(b, len(FAMILIES), device=device))
        weights[:, 3] *= 0.3                                                   # power line stays small
        parts = (self._wander, self._motion, self._muscle, self._powerline)
        noise = sum(weights[:, k, None, None] * _unit(part(b, c, n, device)) for k, part in enumerate(parts))
        centred = x - x.median(dim=-1, keepdim=True).values
        signal_rms = centred.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        snr = self.snr_db[0] + (self.snr_db[1] - self.snr_db[0]) * torch.rand(b, 1, 1, device=device)
        scale = signal_rms / (10 ** (snr / 20))
        apply = (torch.rand(b, 1, 1, device=device) < self.p).float()
        return x + apply * scale * _unit(noise)
