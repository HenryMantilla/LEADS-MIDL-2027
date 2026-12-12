"""Open-ECG-Digitizer outputs -> the same .npz as run_ecgdigitiser.py (rows, signals [n, 12, 5000] float16 mV, NaN = none).

Open-ECG-Digitizer (Stenhede et al., npj Digit. Med. 2026; third_party/baselines/opendigitizer, tag v1.9.4) is run as
released with its configuration for the 2024 Challenge pages (``src/config/inference_wrapper_george-moody-2024.yml``,
layout 3x4 + lead II strip) and ``DATA.save_mode=timeseries_only``. It writes ``<page>_timeseries_canonical.csv``: the
12 leads in the standard order (= our cache order), each where the page printed it, NaN elsewhere, 10,000 samples over
10 s (1 kHz) in microvolts. Here: / 1000 -> mV, and 1 kHz -> 500 Hz by averaging sample pairs (NaN if either is NaN).
A page with no CSV (the pipeline failed on it) stays all NaN.

    python benchmarks/digitize/opendigitizer_to_npz.py --csv-dir DIR --pages DIR --out FILE.npz [--seconds S]

``--signals-out FILE --cache cache/<dataset>/signals.npy`` (full run, 2026-11-25) also writes what
``merl_linear_probe.py --signals-root`` reads: the cache's layout [cache rows, 12, 5000] float16 mV, each digitized
page at its cache row, 0 where the digitizer returned nothing (as ECG-Digitiser's own output, ``nan_to_num``).
"""

from __future__ import annotations

import argparse
import os

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def read(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    assert header == LEADS, f"unexpected lead columns in {path}: {header}"
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64).T / 1000.0   # [12, 10000] mV
    assert data.shape == (12, 10000), data.shape
    return (data[:, 0::2] + data[:, 1::2]) / 2.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", required=True)
    parser.add_argument("--pages", required=True, help="the input folder (every <row>.png gets a row)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=float("nan"), help="wall time of the run (seconds per page = this / n)")
    parser.add_argument("--signals-out", default=None, help="also the cache layout for merl_linear_probe.py --signals-root (see top)")
    parser.add_argument("--cache", default=None, help="with --signals-out: the dataset's cache/<dataset>/signals.npy (its row count)")
    args = parser.parse_args()
    if bool(args.signals_out) != bool(args.cache):
        parser.error("--signals-out and --cache go together")
    rows = sorted(int(f[:-4]) for f in os.listdir(args.pages) if f.endswith(".png") and not f.endswith(".tmp.png"))
    signals, missing = np.full((len(rows), 12, 5000), np.nan, dtype=np.float16), 0
    for i, row in enumerate(rows):
        path = os.path.join(args.csv_dir, f"{row}_timeseries_canonical.csv")
        if os.path.exists(path):
            signals[i] = read(path).astype(np.float16)
        else:
            missing += 1
    np.savez_compressed(args.out, rows=np.array(rows), signals=signals,
                        seconds=np.full(len(rows), args.seconds / max(len(rows), 1)), variant="released")
    print(f"{len(rows) - missing}/{len(rows)} pages digitized -> {args.out}")
    if args.signals_out:
        shape = (np.load(args.cache, mmap_mode="r").shape[0], 12, 5000)
        os.makedirs(os.path.dirname(os.path.abspath(args.signals_out)), exist_ok=True)
        tmp = args.signals_out + ".tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)   # a new file reads as zeros
        index = np.array(rows)
        for i in range(0, len(rows), 1000):
            out[index[i : i + 1000]] = np.nan_to_num(signals[i : i + 1000], nan=0.0)
        out.flush()
        del out
        os.replace(tmp, args.signals_out)
        print(f"{len(rows):,} of {shape[0]:,} cache rows (NaN -> 0) -> {args.signals_out}")


if __name__ == "__main__":
    main()
