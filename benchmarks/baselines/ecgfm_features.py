"""ECG-FM (McKeen et al., arXiv 2408.05178): its released checkpoints -> benchmark features. Own venv (fairseq-signals):

    third_party/baselines/ecgfm/venv/bin/python benchmarks/baselines/ecgfm_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/ECG-FM (Hugging Face wanglab/ecg-fm, sha256-verified 2026-11-13), two releases:
* ``mimic_iv_ecg_physionet_pretrained.pt``: wav2vec 2.0 + CMSC + RLM self-supervised pretraining on MIMIC-IV-ECG and
  PhysioNet 2021 (90.9 M parameters). PhysioNet 2021 holds PTB-XL, CPSC2018, Chapman and Ningbo (unlabelled here, but
  every benchmark dataset, test records included), so its rows need a footnote;
* ``mimic_iv_ecg_finetuned.pt``: the same model fine-tuned on 17 labels from MIMIC-IV-ECG's machine statements.
Model code: fairseq-signals (third_party/baselines/ecgfm/fairseq-signals at 6ffdec7, the framework the README names),
``build_model_from_checkpoint``. Neither checkpoint references a global outside torch's weights-only allowlist
(``torch.serialization.get_unsafe_globals_in_checkpoint`` returns []), so torch.load is forced to weights_only=True.

Input exactly as its preprocessing (fairseq-signals ``scripts/preprocess/ecg/preprocess.py`` and the README's
quickstart, read 2026-11-20): 500 Hz, leads in the standard order (I, II, III, aVR, aVL, aVF, V1-V6), each lead
standardised over the whole record (mean 0, sd 1; a constant lead -> 0), then cut into non-overlapping 5 s segments
(2 per 10 s). The embedding of a segment is its pooled encoder output, ``x.sum(1) / (x != 0).sum(1)``, as the
classifier and ``scripts/embs.py``; a record's feature is the mean over its 2 segments (the quickstart aggregates
segment predictions per record). CPSC2018: the benchmark's 5 s cut repeated to 10 s.

Features, kept by the better mean validation AUROC (the D-BETA rule):
* ``ecgfm_pt``: the pretrained encoder, ``features_only`` output, 768-d;
* ``ecgfm_ft``: the fine-tuned model's ``encoder_out``, 768-d.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": True})   # fairseq-signals passes weights_only=False
from fairseq_signals.models import build_model_from_checkpoint  # noqa: E402  (ECG-FM's framework)

ROOT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "ECG-FM")
CHECKPOINTS = {"pt": "mimic_iv_ecg_physionet_pretrained.pt", "ft": "mimic_iv_ecg_finetuned.pt"}
SEGMENT = 2500


def load_model(which: str, device: torch.device):
    path = os.path.join(ROOT, CHECKPOINTS[which])
    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if unsafe:
        raise SystemExit(f"{path} references non-allowlisted globals {unsafe}: inspect before loading")
    return build_model_from_checkpoint(path).to(device).eval()


def prepare(x: np.ndarray) -> np.ndarray:
    """[B, 12, 5000] mV -> [2B, 12, 2500]: per-lead standardised over the record, then the two 5 s segments."""
    x = x.astype(np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    x = np.where(sd == 0, 0.0, x / np.where(sd == 0, 1.0, sd))          # preprocess.lead_std_divide, strategy 'zero'
    b = x.shape[0]
    return x.reshape(b, 12, 2, SEGMENT).transpose(0, 2, 1, 3).reshape(2 * b, 12, SEGMENT).astype(np.float32)


def encode(model, which: str, x: torch.Tensor) -> torch.Tensor:
    out = model(source=x, mask=False, features_only=True)["x"] if which == "pt" else model(source=x)["encoder_out"]
    return torch.div(out.sum(dim=1), (out != 0).sum(dim=1))           # ecg_transformer_classifier / scripts/embs.py


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    for which in CHECKPOINTS:
        model = load_model(which, device)
        print(f"ECG-FM {which} loaded on {device}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
        out = {}
        for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
            positions = np.arange(args.limit) if args.limit else None
            rows, feats = [], []
            for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
                seg = torch.from_numpy(prepare(x)).to(device)
                with torch.no_grad():
                    z = encode(model, which, seg).view(len(chunk), 2, -1).mean(dim=1)
                feats.append(z.float().cpu().numpy())
                rows.append(chunk)
            rows, v = np.concatenate(rows), np.concatenate(feats)
            out[dataset] = (rows, v)
            print(f"{dataset} {which}: {v.shape}, finite {np.isfinite(v).mean():.1%}, |x| > 0.99 {np.mean(np.abs(v) > 0.99):.1%}, "
                  f"dims with sd < 0.01 {np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
        print("->", protocol.save(f"ecgfm_{which}" + tail, f"ECG-FM {CHECKPOINTS[which]} (500 Hz, per-lead z-score, mean of "
                                  "two 5 s segment embeddings)", out))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
