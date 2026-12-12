"""ST-MEM (Na et al., ICLR 2024, arXiv 2402.09450): its released pretrained encoder -> benchmark features. Own venv:

    third_party/baselines/stmem/venv/bin/python benchmarks/baselines/stmem_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/ST-MEM/encoder/st_mem_vit_base_encoder.pth (the official README's Google Drive
link; no published checksum), the ViT-B encoder after self-supervised pretraining (masked reconstruction) on Chapman
10,247 + Ningbo 34,905 + CODE-15 143,328 ECGs at 250 Hz. Chapman and Ningbo are CSN's sources (unlabelled), so its CSN
column needs a footnote. 85.2 M parameters. Model code: the repo's ``models/encoder/st_mem_vit.py``
(third_party/baselines/stmem/repo at 311c644), ``st_mem_vit_base(num_leads=12)``, the checkpoint's ``model`` keys
loaded with strict=True.

Input exactly as its downstream evaluation (repo ``configs/downstream/st_mem.yaml`` eval_transforms and
``util/transforms.py``, read 2026-11-20): 10 s resampled to 250 Hz with ``scipy.signal.resample`` (2,500 samples), leads
in the standard order (its ``data/process_ecg.py`` orders leads by name: I, II, III, aVR, aVL, aVF, V1-V6), then
``n_crop`` = 3 crops of 2,250 samples (9 s) starting at 0, 1 and 2 s; each crop high-pass 0.67 Hz and low-pass 40 Hz
(5th-order Butterworth, sosfiltfilt) and standardised over all its leads and samples together. Its evaluation averages
the model's outputs over the 3 crops; here the feature is the mean of the 3 crops' encodings, which a linear probe
turns into the same mean of logits. CPSC2018: the benchmark's 5 s cut repeated to 10 s.

Feature ``stmem``: ``forward_encoding``, ST-MEM's own representation (LayerNorm of the mean of every lead's patch
tokens, SEP tokens removed; what its linear and fine-tuning heads read), 768-d.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

sys.path.insert(0, os.path.join(protocol.REPO, "third_party", "baselines", "stmem", "repo"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from models.encoder.st_mem_vit import st_mem_vit_base  # noqa: E402  (ST-MEM's code)
from util.transforms import HighpassFilter, LowpassFilter, NCrop, Resample, Standardize  # noqa: E402  (ST-MEM's code)

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "ST-MEM", "encoder", "st_mem_vit_base_encoder.pth")
FS = 250
RESAMPLE, CROPS = Resample(target_fs=FS), NCrop(crop_length=2250, num_segments=3)
FILTERS = (HighpassFilter(fs=FS, cutoff=0.67), LowpassFilter(fs=FS, cutoff=40), Standardize(axis=(-1, -2)))


def load_model(device: torch.device):
    model = st_mem_vit_base(num_leads=12)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def prepare(record: np.ndarray) -> np.ndarray:
    """[12, 5000] mV at 500 Hz -> [3, 12, 2250]: ST-MEM's eval transforms, in its order."""
    crops = CROPS(RESAMPLE(record.astype(np.float64), fs=protocol.RATE))
    out = []
    for crop in crops:
        for f in FILTERS:
            crop = f(crop)
        out.append(crop)
    return np.stack(out).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    print(f"ST-MEM loaded on {device}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    out = {}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, feats = [], []
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
            crops = torch.from_numpy(np.stack([prepare(r) for r in x])).to(device)       # [B, 3, 12, 2250]
            b = crops.shape[0]
            with torch.no_grad():
                z = model.forward_encoding(crops.flatten(0, 1)).view(b, 3, -1).mean(dim=1)
            feats.append(z.float().cpu().numpy())
            rows.append(chunk)
        rows, v = np.concatenate(rows), np.concatenate(feats)
        out[dataset] = (rows, v)
        print(f"{dataset}: {v.shape}, |x| > 0.99 {np.mean(np.abs(v) > 0.99):.1%}, dims with sd < 0.01 "
              f"{np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    print("->", protocol.save("stmem" + tail, "ST-MEM ViT-B encoder (250 Hz, 3 crops of 9 s, its eval filters, "
                              "forward_encoding)", out))


if __name__ == "__main__":
    main()
