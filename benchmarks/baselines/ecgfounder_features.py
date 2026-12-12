"""ECGFounder (Li et al., NEJM AI 2025, arXiv 2410.04133): its released 12-lead model -> benchmark features. Own venv:

    third_party/baselines/ecgfounder/venv/bin/python benchmarks/baselines/ecgfounder_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/ECGFounder/12_lead_ECGFounder.pth (Hugging Face PKUDigitalHealth/ECGFounder,
sha256-verified 2026-11-13): Net1D (a 1-D RegNet-style CNN, 30.9 M parameters) trained supervised on 150 diagnosis
labels of ~10.8 M HEEDB ECGs (no known overlap with the benchmark). The file also holds optimizer state and numpy
scalars; it loads with weights_only=True once ``numpy.core.multiarray.scalar`` and numpy dtypes are allowlisted (no full
unpickle). Model code: the repo's ``net1d.py`` (third_party/baselines/ecgfounder/repo at 04edac7), built as its
``finetune_model.ft_12lead_ECGFounder``; every key matched with strict=True.

Input exactly as its ``dataset.py`` (the README: "strictly follow the preprocessing steps in dataset.py", read
2026-11-20): 500 Hz, 10 s, leads in the standard order (dataset.py reorders MIMIC's file order to the standard one,
"leads of MIMIC-ECG are different with leads of HEEDB"), NaN -> 0, its ``util.filter_bandpass`` (50 Hz notch, 4th-order
Butterworth band-pass 0.67-40 Hz, filtfilt, minus a 0.4 s median-filter baseline), then one z-score over the whole
record (all leads together, + 1e-8). CPSC2018: the benchmark's 5 s cut repeated to 10 s.

Feature ``ecgfounder``: ``deep_features``, the time-averaged last stage (1,024-d), what its linear-probe mode
(``linear_prob=True``: everything frozen but ``dense``) reads.
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

sys.path.insert(0, os.path.join(protocol.REPO, "third_party", "baselines", "ecgfounder", "repo"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from net1d import Net1D  # noqa: E402  (ECGFounder's code)
from util import filter_bandpass  # noqa: E402  (ECGFounder's code)

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "ECGFounder", "12_lead_ECGFounder.pth")


def load_model(device: torch.device):
    model = Net1D(in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, verbose=False,
                  use_bn=False, use_do=False, n_classes=150, return_features=True)   # as ft_12lead_ECGFounder
    from numpy._core.multiarray import scalar
    with torch.serialization.safe_globals([(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType]):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def prepare(record: np.ndarray) -> np.ndarray:
    """[12, 5000] mV at 500 Hz -> [12, 5000]: dataset.py's NaN -> 0, filter_bandpass, whole-record z-score."""
    x = filter_bandpass(np.nan_to_num(record.astype(np.float64), nan=0), 500)
    return ((x - np.mean(x)) / (np.std(x) + 1e-8)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4, help="processes for the filters (~5 ms per record each)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    print(f"ECGFounder loaded on {device}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    out = {}
    with Pool(args.workers) as pool:
        for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
            positions = np.arange(args.limit) if args.limit else None
            rows, feats = [], []
            for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
                ecg = torch.from_numpy(np.stack(pool.map(prepare, list(x)))).to(device)
                with torch.no_grad():
                    _, z = model(ecg)
                feats.append(z.float().cpu().numpy())
                rows.append(chunk)
            rows, v = np.concatenate(rows), np.concatenate(feats)
            out[dataset] = (rows, v)
            print(f"{dataset}: {v.shape}, finite {np.isfinite(v).mean():.1%}, dims with sd < 0.01 "
                  f"{np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    print("->", protocol.save("ecgfounder" + tail, "ECGFounder 12-lead Net1D (500 Hz, its band-pass + median baseline, "
                              "whole-record z-score, deep_features)", out))


if __name__ == "__main__":
    main()
