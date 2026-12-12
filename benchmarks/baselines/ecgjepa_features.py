"""ECG-JEPA of Kim (arXiv 2410.08559): its two released encoders -> benchmark features. Own venv:

    third_party/baselines/ecgjepa_kim/venv/bin/python benchmarks/baselines/ecgjepa_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/ECG-JEPA/{random_masking/random,multiblock_masking/multiblock}_epoch100.pth
(the official README's Google Drive links; no published checksum), both a ViT-B (12 x 768, 16 heads, 85.4 M
parameters) after 100 epochs of JEPA pretraining with random or multi-block masking. Pretraining data (its README and
``ecg_data.py``): Shaoxing (PhysioNet ``ecg-arrhythmia``, CSN's source, unlabelled) + CODE-15, so the CSN column needs
the same footnote as ST-MEM. Which of the two is reported is decided on validation (the benchmark's rule), not here.
Model code: the repo's ``ecg_jepa.py`` (third_party/baselines/ecgjepa_kim/repo at d937ad2), built with the parameters
of its ``models.load_encoder``; the checkpoint's ``encoder`` keys loaded with strict=True.

Input exactly as its own data code (``ecg_data.py``, read 2026-12-06): 8 leads I, II, V1-V6 (its ``reduced_lead``,
the same lead names in our order), 10 s resampled to 250 Hz with ``scipy.signal.resample`` (2,500 samples), raw
millivolts: neither its pretraining nor its linear evaluation normalises the signal. CPSC2018: the benchmark's 5 s
cut repeated to 10 s.

Feature: ``representation`` (its README / tutorial feature, what its linear evaluation reads): the mean of all
8 x 50 output tokens after the final LayerNorm, 768-d. Its attention is restricted to the same lead or the same time
patch (``_cross_attention_mask``), as in pretraining.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

sys.path.insert(0, os.path.join(protocol.REPO, "third_party", "baselines", "ecgjepa_kim", "repo"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample  # noqa: E402
from ecg_jepa import ecg_jepa  # noqa: E402  (ECG-JEPA's code)

WEIGHTS = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "ECG-JEPA")
CHECKPOINTS = {"ecgjepa_random": os.path.join(WEIGHTS, "random_masking", "random_epoch100.pth"),
               "ecgjepa_multiblock": os.path.join(WEIGHTS, "multiblock_masking", "multiblock_epoch100.pth")}
# Its models.load_encoder, verbatim: the encoder half of the pretrained model (the predictor is built but unused).
PARAMS = dict(encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=16, predictor_embed_dim=384, predictor_depth=6,
              predictor_num_heads=12, c=8, pos_type="sincos", mask_scale=(0, 0), leads=[0, 1, 2, 3, 4, 5, 6, 7])
LEADS = [protocol.LEAD_ORDER.index(name) for name in ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")]   # its reduced_lead
SAMPLES = 2500   # 10 s at 250 Hz, what representation() asserts


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    encoder = ecg_jepa(**PARAMS).encoder
    encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["encoder"], strict=True)
    return encoder.to(device).eval()


def prepare(x: np.ndarray) -> np.ndarray:
    """[B, 12, 5000] mV at 500 Hz -> [B, 8, 2500] mV at 250 Hz: its lead subset, then its FFT resampling."""
    return resample(x[:, LEADS].astype(np.float64), SAMPLES, axis=-1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {name: load_model(path, device) for name, path in CHECKPOINTS.items()}   # both in one pass over the data
    for name, m in models.items():
        print(f"{name} loaded on {device}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters", flush=True)

    out = {name: {} for name in models}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, feats = [], {name: [] for name in models}
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
            wave = torch.from_numpy(prepare(x)).to(device)
            with torch.no_grad():
                for name, m in models.items():
                    feats[name].append(m.representation(wave).float().cpu().numpy())
            rows.append(chunk)
        rows = np.concatenate(rows)
        for name in models:
            v = np.concatenate(feats[name])
            out[name][dataset] = (rows, v)
            print(f"{name} {dataset}: {v.shape}, dims with sd < 0.01 {np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    for name in models:
        print("->", protocol.save(name + tail, f"ECG-JEPA (Kim) ViT-B, {name.split('_')[1]} masking (8 leads, 250 Hz, "
                                  "raw mV, mean of its output tokens)", out[name]))


if __name__ == "__main__":
    main()
