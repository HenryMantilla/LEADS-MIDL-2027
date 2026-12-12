"""anyECG-chat (AAAI 2026, arXiv 2506.00942): its MIMIC-pretrained ECG encoder -> benchmark features. Own venv:

    third_party/baselines/anyecgchat/venv/bin/python benchmarks/baselines/anyecgchat_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/anyECG-chat/vit_base_sigmoid/model_epoch9.bin (Hugging Face cucl2/anyECG-chat),
the ECG encoder pretrained on MIMIC-IV-ECG reports with a sigmoid contrastive loss, before any chat stage. The stage-3
encoder (``stage3_ckpt/ecg_model.pth``) is not used: it was trained further on instruction data, which may include the
benchmark datasets. Model code: the repo's ``anyecg/ecgvit.py`` (third_party/baselines/anyecgchat/repo at b2823ef),
``ecg_vit_base`` with ``fc`` without bias, loaded as the repo's ``get_ecg_encoder`` does, every key matched.

Input exactly as the repo (``anyecg/utils.py``, checked 2026-11-16): 10 s resampled to 100 Hz with
``scipy.signal.resample`` (1,000 samples), leads in the standard order (the repo reorders MIMIC by lead name), each lead
min-max scaled to [-1, 1], NaN -> 0. The ViT cuts each lead into 5 patches of 2 s: 60 tokens + CLS.
CPSC2018: the benchmark's 5 s cut repeated to 10 s.

Features, both from one pass; the table keeps the one with the better mean validation AUROC (the D-BETA rule):
* ``anyecg_meantok``: mean of the transformer's 60 output patch tokens (``encode``), 768-d (the rule of every model);
* ``anyecg_clip``: ``fc(norm(CLS))``, the 512-d embedding its contrastive pretraining aligned with the reports.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

sys.path.insert(0, os.path.join(protocol.REPO, "third_party", "baselines", "anyecgchat", "repo"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample  # noqa: E402
from torch import nn  # noqa: E402
from anyecg.ecgvit import ecg_vit_base  # noqa: E402  (anyECG-chat's code)

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "anyECG-chat", "vit_base_sigmoid", "model_epoch9.bin")


def load_model(device: torch.device):
    model = ecg_vit_base()
    model.fc = nn.Linear(model.fc.in_features, model.fc.out_features, bias=False)   # as the repo's get_ecg_encoder
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = {k.replace("ecg_model.model.", ""): v for k, v in state.items() if k.startswith("ecg_model.model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"anyECG-chat checkpoint does not match ecg_vit_base: missing {missing}, unexpected {unexpected}")
    return model.to(device).eval()


def prepare(x: np.ndarray) -> np.ndarray:
    """[B, 12, 5000] mV at 500 Hz -> [B, 12, 1000] at 100 Hz, each lead to [-1, 1] (anyecg/utils.py::ecg_transform)."""
    x = resample(x.astype(np.float64), 1000, axis=-1)
    low, high = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    return np.nan_to_num((x - low) / (high - low) * 2 - 1, nan=0.0).astype(np.float32)   # a flat lead -> NaN -> 0, as theirs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    out = {"meantok": {}, "clip": {}}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, meantok, clip = [], [], []
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
            with np.errstate(invalid="ignore", divide="ignore"):
                ecg = torch.from_numpy(prepare(x)).to(device)
            with torch.no_grad():
                tokens = model.encode(ecg)                                  # [B, 61, 768], CLS first
                meantok.append(tokens[:, 1:].mean(dim=1).float().cpu().numpy())
                clip.append(model.fc(model.norm(tokens[:, 0])).float().cpu().numpy())
            rows.append(chunk)
        rows = np.concatenate(rows)
        out["meantok"][dataset], out["clip"][dataset] = (rows, np.concatenate(meantok)), (rows, np.concatenate(clip))
        for name in out:
            v = out[name][dataset][1]
            print(f"{dataset} {name}: {v.shape}, |x| > 0.99 {np.mean(np.abs(v) > 0.99):.1%}, "
                  f"dims with sd < 0.01 {np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    print("->", protocol.save("anyecg_meantok" + tail, "anyECG-chat MIMIC encoder (100 Hz, per-lead [-1, 1], mean output token)",
                              out["meantok"]))
    print("->", protocol.save("anyecg_clip" + tail, "anyECG-chat MIMIC encoder (100 Hz, per-lead [-1, 1], contrastive fc(norm(CLS)))",
                              out["clip"]))


if __name__ == "__main__":
    main()
