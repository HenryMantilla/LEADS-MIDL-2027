"""Signal-encoder input when parts of the record are missing (digitized pages, printed windows), 2026-11-28.

The encoder's patch embedding divides a record by ``1.4826 * median(|x|)`` over all leads and samples
(``model/jepa.py::KorsAmplitudePatchEmbed``), after each lead's median is removed. A page shows 25 % of 11 leads, so
about 70 % of a digitized record is 0: both medians are 0, the DC offset stays and the scale falls to its 1e-3 floor
(~65x too small, every record). Here the centring and the scale use the observed samples only; missing samples enter
the encoder as 0 mV, as before. Nothing else changes: same weights, same probe.

Missing = an exact-zero run of at least ``MIN_RUN`` samples (100 ms) in a lead, read off the input itself, so the true
signal on the printed windows and a digitizer's output (NaN stored as 0, including leads it lost) follow one rule.
Evaluation only (``merl_linear_probe.py --observed-only``); the model code is not touched and the default is off.
"""

from types import MethodType

import numpy as np
import torch

MIN_RUN = 50   # 100 ms at 500 Hz


def missing_samples(x: np.ndarray, min_run: int = MIN_RUN) -> np.ndarray:
    """``[leads, L]`` -> bool: True inside exact-zero runs of at least ``min_run`` samples."""
    zero = np.pad(x == 0, ((0, 0), (1, 1))).astype(np.int8)
    out = np.zeros(x.shape, dtype=bool)
    for lead, step in enumerate(np.diff(zero, axis=1)):
        for a, b in zip(np.flatnonzero(step == 1), np.flatnonzero(step == -1)):
            if b - a >= min_run:
                out[lead, a:b] = True
    return out


def signal_input(x: np.ndarray, mode: str) -> torch.Tensor:
    """Each lead minus the median of its observed samples; NaN marks the missing ones."""
    assert mode == "center", f"observed-only input is defined for data.normalize='center', not {mode!r}"
    missing = missing_samples(x)
    y = x.astype(np.float32, copy=True)
    for lead in range(len(y)):
        seen = ~missing[lead]
        if seen.any():
            y[lead] -= np.median(y[lead][seen])
    y[missing] = np.nan
    return torch.from_numpy(y)


def _forward(self, x: torch.Tensor) -> torch.Tensor:
    """``KorsAmplitudePatchEmbed.forward`` with the scale over the observed (non-NaN) samples."""
    flat = x.float().abs().flatten(1)
    scale = torch.nan_to_num(flat.nanmedian(dim=1).values * 1.4826, nan=0.0).clamp_min(1e-3)
    x = torch.nan_to_num(x, nan=0.0)
    vcg = torch.einsum("ij,bjl->bil", self.kors.to(x.dtype), x)
    shape = self.norm(self.proj(vcg / scale.to(vcg.dtype)[:, None, None]).transpose(1, 2))
    b, axes, length = vcg.shape
    patches = vcg.float().view(b, axes, length // self.patch_size, self.patch_size)
    size = torch.cat([patches.amax(-1) - patches.amin(-1), patches.mean(-1)], dim=1).transpose(1, 2)
    size = torch.asinh(size / 0.1)
    log_scale = torch.log(scale)[:, None, None].expand(-1, size.size(1), 1)
    return shape + self.amplitude(torch.cat([size, log_scale], dim=-1)).to(shape.dtype)


def use_observed(model) -> None:
    """Both patch embeddings (context and EMA) take their scale from the observed samples."""
    for module in (model.patch_embed, model.target_patch_embed):
        assert type(module).__name__ == "KorsAmplitudePatchEmbed", type(module).__name__
        module.forward = MethodType(_forward, module)
