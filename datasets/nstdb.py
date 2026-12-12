"""Real ECG noise for the robustness test: the MIT-BIH Noise Stress Test Database (NSTDB).

Moody, Muldrow & Mark 1984; physionet.org/content/nstdb (set ``NSTDB_ROOT`` to the folder holding ``bw``, ``em``,
``ma``). Three 30-minute, 2-channel recordings of noise alone, made on active volunteers with electrodes placed where
the ECG is small: ``bw`` baseline wander, ``em`` electrode motion, ``ma`` muscle artifact.

``record_noise`` cuts a fixed 10 s window per (dataset, record), mixes the two channels into 12 leads with fixed
random unit weights, and scales it to the requested SNR (power ratio, signal = median-centred record over all leads,
or over its first part for the 5 s CPSC protocol). Every model sees the same noise. Pretraining never sees these
recordings (it uses the synthetic artifacts of ``model/ecg_noise.py``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import numpy as np

KINDS = ("bw", "em", "ma")   # the position of a kind seeds its windows: keep this order (results depend on it)
NOISE_SEED = 11


@lru_cache(maxsize=3)
def load(kind: str, rate: int = 500) -> np.ndarray:
    """``[2, N]`` float32 noise at ``rate`` Hz, each channel mean-removed (NSTDB is 360 Hz)."""
    import wfdb
    from scipy.signal import resample_poly

    root = os.environ.get("NSTDB_ROOT")
    if not root:
        raise SystemExit("set NSTDB_ROOT to the MIT-BIH Noise Stress Test Database folder (physionet.org/content/nstdb)")
    signal = wfdb.rdrecord(os.path.join(root, kind)).p_signal.T.astype(np.float64)   # [2, N] mV
    signal = resample_poly(signal, rate, 360, axis=1)
    return (signal - signal.mean(axis=1, keepdims=True)).astype(np.float32)


def record_noise(kind: str, dataset: str, row: int, snr_db: float, x: np.ndarray,
                 valid: Optional[int] = None) -> np.ndarray:
    """Noise ``[leads, L]`` to add to record ``x`` (``[leads, L]`` mV) at ``snr_db``; zero beyond ``valid`` samples."""
    leads, length = x.shape
    used = valid or length
    rng = np.random.default_rng([NOISE_SEED, sum(map(ord, dataset)), int(row), KINDS.index(kind)])
    source = load(kind)
    start = int(rng.integers(0, source.shape[1] - length))
    mix = rng.normal(size=(leads, source.shape[0]))
    mix /= np.linalg.norm(mix, axis=1, keepdims=True)
    noise = (mix @ source[:, start:start + length]).astype(np.float32)
    noise[:, used:] = 0.0
    centred = x[:, :used] - np.median(x[:, :used], axis=1, keepdims=True)
    signal_power = float(np.mean(centred ** 2))
    noise_power = float(np.mean(noise[:, :used] ** 2)) or 1e-12
    return noise * np.float32(np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10))))
