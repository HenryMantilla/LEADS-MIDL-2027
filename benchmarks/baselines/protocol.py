"""The benchmark's input signals for other groups' encoders, with numpy only (2026-11-13).

Each published model runs in its own environment (``third_party/baselines/<model>/venv``, its repo next to it), so
none of its code or dependencies mix with ours. The only shared parts are this file (numpy) and two files on disk:

* in: ``benchmarks/features/baselines/records.npz`` (``export_records.py``, run with our venv): per dataset the
  cache rows every task uses (train / val / test) and how many samples of each are kept;
* out: ``benchmarks/features/baselines/<model>.npz``: ``<dataset>/rows``, ``<dataset>/x`` [n, D] and ``kind``, the
  format ``merl_linear_probe.py --features`` probes.

The signals are those of the evaluation protocol (benchmarks/merl_linear_probe.py): cache/<dataset>/signals.npy, 500 Hz, 10 s,
12 leads in our LEAD_ORDER (I, II, III, aVR, aVL, aVF, V1-V6), millivolts; CPSC2018 cut to its first 5 s and the
same 5 s repeated to 10 s (``merl_linear_probe.CacheRows``; ``cpsc_full`` keeps 10 s, shorter records repeated).
An adapter then brings them to what its model was trained on (rate, length, scaling), nothing else.
"""

from __future__ import annotations

import os
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO, "benchmarks", "features", "baselines")
RECORDS = os.path.join(OUT_DIR, "records.npz")
DATASETS = ("cpsc2018", "csn", "ptbxl")
LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
RATE, LENGTH = 500, 5000


def records(cpsc_full: bool = False) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """dataset -> (cache rows, samples of real signal kept per row)."""
    stored = np.load(RECORDS)
    out = {}
    for d in DATASETS:
        key = "keep_full" if (d == "cpsc2018" and cpsc_full) else "keep"
        out[d] = (stored[f"{d}/rows"], stored[f"{d}/{key}"])
    return out


def batches(dataset: str, batch_size: int = 64, cpsc_full: bool = False,
            positions: Optional[np.ndarray] = None, signals_root: Optional[str] = None
            ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """``(rows [B], x [B, 12, 5000] float32 mV)``: the kept samples, then the same samples repeated to 10 s.

    One batch in memory at a time (64 records = 15 MB); ``positions`` picks some of the records (a check).
    ``signals_root``: digitized pages instead of the cache (``<DIR>/<dataset>/signals.npy``, the cache layout, 0 where
    the page shows nothing; benchmarks/digitize/, 2026-11-25). A page holds every record at 10 s (CPSC2018's short
    records already repeated), so all of it is kept and nothing is refilled."""
    rows, keep = records(cpsc_full or bool(signals_root))[dataset]
    if positions is not None:
        rows, keep = rows[positions], keep[positions]
    cache = np.load(os.path.join(signals_root, dataset, "signals.npy") if signals_root
                    else os.path.join(REPO, "cache", dataset, "signals.npy"), mmap_mode="r")
    for start in range(0, len(rows), batch_size):
        chunk, kept = rows[start:start + batch_size], keep[start:start + batch_size]
        x = np.stack([np.asarray(cache[int(r)], dtype=np.float32) for r in chunk])
        for i, k in enumerate(kept):
            if k < LENGTH and not signals_root:
                x[i] = np.tile(x[i, :, :k], (1, -(-LENGTH // k)))[:, :LENGTH]
        yield chunk, x


def save(name: str, kind: str, features: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> str:
    """Write ``benchmarks/features/baselines/<name>.npz`` for ``merl_linear_probe.py --features``."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}.npz")
    arrays = {"kind": np.array(kind)}
    for d, (rows, x) in features.items():
        arrays[f"{d}/rows"], arrays[f"{d}/x"] = np.asarray(rows, dtype=np.int64), np.asarray(x, dtype=np.float32)
    np.savez(path, **arrays)
    return path


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    """``[B, 12, 5000]`` at 500 Hz -> ``rate`` Hz by linear interpolation over the same 10 s."""
    if rate == RATE:
        return x
    n = int(round(LENGTH * rate / RATE))
    old, new = np.arange(LENGTH) / RATE, np.arange(n) / rate
    return np.stack([np.stack([np.interp(new, old, lead) for lead in record]) for record in x]).astype(np.float32)


def minmax(x: np.ndarray) -> np.ndarray:
    """MERL's scaling: each record to [0, 1] over all its leads together (MERL finetune_dataset.py)."""
    low = x.min(axis=(1, 2), keepdims=True)
    high = x.max(axis=(1, 2), keepdims=True)
    return (x - low) / (high - low + 1e-8)
