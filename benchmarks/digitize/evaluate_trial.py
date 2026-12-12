"""How well do the digitizers recover our kit pages? Per lead, on what the page prints (2026-11-25 trial).

Truth = the cache signal the page was drawn from (mV, 500 Hz). Window = where the 3 x 4 + lead II page shows a lead
(lead II: all 10 s; the others 2.5 s at column c -> 2.5 c s). Per page and lead, on that window:
* coverage: share of the window's samples the digitizer returned (not NaN);
* SNR (dB) as the 2024 Challenge scores it, missing samples counted as 0: 10 log10(sum x^2 / sum (x - x_hat)^2);
* SNR after removing each window's mean from both (insensitive to a baseline offset);
* Pearson r on the returned samples;
* r at the best time shift within +-0.3 s (truth shifted, prediction kept) and that shift's size in ms: separates a
  time error (a lead placed or stretched wrongly) from a shape error.
Means over the 12 leads, then over pages (median in brackets).

    python benchmarks/digitize/evaluate_trial.py --dataset ptbxl --out FILE.md  NAME@PAGESET=FILE.npz ...
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
COLUMN = [0, None, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]   # None = the 10 s strip


def window(lead: int) -> slice:
    return slice(0, 5000) if COLUMN[lead] is None else slice(1250 * COLUMN[lead], 1250 * (COLUMN[lead] + 1))


MAX_SHIFT = 150   # samples = 0.3 s


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 10 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def scores(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[12, 6]: coverage, SNR, centred SNR, r, r at the best shift, |best shift| in ms."""
    out = np.full((12, 6), np.nan)
    for lead in range(12):
        x, p = truth[lead, window(lead)].astype(np.float64), pred[lead, window(lead)].astype(np.float64)
        ok = np.isfinite(p)
        p0 = np.where(ok, p, 0.0)
        out[lead, 0] = ok.mean()
        out[lead, 1] = 10 * np.log10(np.sum(x ** 2) / max(np.sum((x - p0) ** 2), 1e-12))
        xc, pc = x - x.mean(), np.where(ok, p - (p[ok].mean() if ok.any() else 0.0), 0.0)
        out[lead, 2] = 10 * np.log10(np.sum(xc ** 2) / max(np.sum((xc - pc) ** 2), 1e-12))
        out[lead, 3] = pearson(x[ok], p[ok])
        w, best = window(lead), (np.nan, np.nan)
        padded = np.pad(truth[lead].astype(np.float64), MAX_SHIFT, mode="edge")
        for shift in range(-MAX_SHIFT, MAX_SHIFT + 1, 2):
            xs = padded[w.start + MAX_SHIFT + shift : w.stop + MAX_SHIFT + shift]
            r = pearson(xs[ok], p[ok])
            if np.isfinite(r) and not r <= best[0]:
                best = (r, abs(shift) * 2.0)
        out[lead, 4:6] = best
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ptbxl")
    parser.add_argument("--out", required=True)
    parser.add_argument("runs", nargs="+", help="NAME=FILE.npz")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cache = np.load(f"cache/{args.dataset}/signals.npy", mmap_mode="r")
    lines = ["# Digitizer trial on our kit pages (2026-11-25)", "",
             "PTB-XL pages drawn by `kit_images.py pages` at 200 dpi (the Challenge resolution), the same records and "
             "seeds as the `kitrgb` set. Scores on the printed window of each lead (see the script); mean over leads, "
             "then over pages, median in brackets.", "",
             "| Run | Pages | Coverage | SNR (dB) | SNR, centred (dB) | r | r, best shift | shift (ms) | Pages with r < 0.5 | s / page |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    per_lead = {}
    masks = {}
    for run in args.runs:
        name, path = run.split("=", 1)
        data = np.load(path, allow_pickle=False)
        rows, signals = data["rows"], data["signals"]
        s = np.stack([scores(np.nan_to_num(np.asarray(cache[r], dtype=np.float64)), signals[i]) for i, r in enumerate(rows)])
        page = np.nanmean(s, axis=1)   # [pages, 6]
        cells = [f"{np.nanmean(page[:, k]):.{0 if k == 5 else 2}f} [{np.nanmedian(page[:, k]):.{0 if k == 5 else 2}f}]" for k in range(6)]
        bad = int(np.sum(~(page[:, 3] >= 0.5)))
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + f" | {bad} | {np.nanmean(data['seconds']):.2f} |")
        per_lead[name] = np.nanmean(s, axis=0)
        masks[name] = {k: data[k] for k in data.files if k.startswith("mask_")}
    lines += ["", "## r per lead (mean over pages)", "", "| Run | " + " | ".join(LEADS) + " |", "|---" * 13 + "|"]
    for name, table in per_lead.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in table[:, 3]) + " |")
    # only runs on the same pages: names end in the same "@<page set>"
    pairs = [(a, b) for a in masks for b in masks
             if a < b and masks[a] and masks[b] and a.split("@")[-1] == b.split("@")[-1]]
    agreement = []
    for a, b in pairs:
        shared = sorted(set(masks[a]) & set(masks[b]))
        if shared:
            same = np.mean([np.mean(masks[a][k] == masks[b][k]) for k in shared])
            agreement.append(f"- {a} vs {b}: {len(shared)} pages, {100 * same:.4f} % of mask pixels identical")
    if agreement:
        lines += ["", "## nnU-Net mask agreement between variants (first 12 pages of each run)", ""] + agreement
    text = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
