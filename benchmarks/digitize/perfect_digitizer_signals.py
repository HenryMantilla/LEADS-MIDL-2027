"""The perfect digitizer as a signal folder.

A digitizer that makes no tracing errors returns the true signal, but only what the page prints: each lead's 2.5 s
window of the 3 x 4 layout and lead II's 10 s strip, zero elsewhere. This writes exactly the input that
``merl_linear_probe.py --page-windows`` gives our teacher (records shorter than 10 s repeated first, then the page
mask), in the cache layout that ``--signals-root`` reads (``<out>/<dataset>/signals.npy``, float16, every cache row),
so models that only take a signal folder (D-BETA: ``benchmarks/baselines/dbeta_features.py --signals-root``) get the
same perfect-digitizer input. CPU only, a few minutes.

    python benchmarks/digitize/perfect_digitizer_signals.py --out $DIGITIZE_DIR/perfect/signals
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from merl_linear_probe import page_windows_mask, record_lengths   # noqa: E402

CHUNK = 1000


def layout_mask(layout: str, samples: int) -> np.ndarray:
    """[12, samples]: ``page`` = what the page prints (each lead's 2.5 s column window + lead II's 10 s strip);
    ``staggered`` = the page without the lead II strip (every lead 2.5 s, in its own column: at any moment 3 leads);
    ``aligned`` = every lead in the same first 2.5 s (at that moment all 12 leads). staggered vs aligned: the same 25 %
    of every lead, missing leads vs missing time (2026-11-26, why our encoder loses more than D-BETA on a page)."""
    if layout == "page":
        return page_windows_mask(samples)
    mask = np.zeros((12, samples), dtype=np.float32)
    quarter = samples // 4
    if layout == "aligned":
        mask[:, :quarter] = 1.0
    elif layout == "staggered":
        page = page_windows_mask(samples)
        mask[:] = page
        mask[1] = 0.0
        mask[1, :quarter] = 1.0   # lead II only in its column (column 0), like I and III
    else:
        raise ValueError(layout)
    return mask


def build(dataset: str, out: str, layout: str = "page") -> None:
    src = np.load(f"cache/{dataset}/signals.npy", mmap_mode="r")
    n, leads, samples = src.shape
    mask = layout_mask(layout, samples)
    lengths = record_lengths(dataset, range(n), samples)   # None unless some record is shorter than 10 s (CPSC2018)
    path = os.path.join(out, dataset, "signals.npy")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npy"
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=src.shape)
    refilled = 0
    for start in range(0, n, CHUNK):
        x = np.nan_to_num(np.asarray(src[start:start + CHUNK], dtype=np.float32))
        if lengths is not None:   # the CacheRows rule: fill the zero padding by repeating the record
            for i, keep in enumerate(lengths[start:start + CHUNK]):
                if keep < samples:
                    rest = samples - keep
                    x[i, :, keep:] = np.tile(x[i, :, :keep], (1, -(-rest // keep)))[:, :rest]
                    refilled += 1
        dst[start:start + CHUNK] = (x * mask).astype(np.float16)
    dst.flush()
    del dst
    os.replace(tmp, path)
    kept = mask.mean(axis=1)
    print(f"{dataset}: {n:,} rows -> {path} ({refilled} short records repeated; kept per lead: "
          f"{', '.join(f'{k:.2f}' for k in kept)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="folder of <dataset>/signals.npy")
    parser.add_argument("--datasets", nargs="+", default=["ptbxl", "cpsc2018", "csn"])
    parser.add_argument("--layout", default="page", choices=["page", "staggered", "aligned"],
                        help="page = the perfect digitizer (default); staggered / aligned = the gap test (2026-11-26)")
    args = parser.parse_args()
    for dataset in args.datasets:
        build(dataset, args.out, args.layout)


if __name__ == "__main__":
    main()
