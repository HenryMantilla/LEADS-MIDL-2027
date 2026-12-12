"""HeartLang (Jin et al., ICLR 2025): frozen ECG language model -> benchmark features. Run with its own venv:

    third_party/baselines/heartlang/venv/bin/python benchmarks/baselines/heartlang_features.py [--limit N] [--cpsc-full]

Weights: checkpoints/comparison_models/HeartLang/checkpoints/pretrain/MIMIC-IV/checkpoint-200.pth (Hugging Face
PKUDigitalHealth/HeartLang, pretrained on MIMIC-IV-ECG). Model and tokenizer code: the repo (third_party/baselines/
heartlang/repo at a08afd8): ``modeling_pretrain.ST_ECGFormer`` with the fine-tuning model's settings
(``HeartLang_finetune_base``: 12 layers, 768-d, 8 heads, MLP 1,024, 256 tokens of 96 samples), every key matched; and
``QRSTokenizer`` (fs 100, max_len 256, token_len 96): R peaks found on lead I with wfdb's XQRS, each lead cut into one
96-sample "word" per beat (bounded by the midpoints to the neighbouring beats, zero-padded), all 12 leads in sequence,
each word tagged with its lead (1-12) and second (1-10); padding words have lead 0.

Input (checked 2026-11-16). HeartLang pretrained on MIMIC-IV-ECG prepared by ``mimic_preprocess.py``: resampled to
100 Hz with ``scipy.signal.resample``, leads in the standard order, band-passed 0.67-40 Hz (Butterworth order 5,
filtfilt), in mV, no scaling (``is_norm=False``). Its downstream scripts differ by dataset (CPSC2018 and CSN: each
record min-max scaled to [-3, 3]; PTB-XL: a standard scaler). So both scalings are run on the pretraining input:
* ``mv``: as pretrained (mV);
* ``minmax3``: then each record min-max scaled to [-3, 3] over all leads (its CPSC2018 / CSN fine-tuning input).
The tokenizer runs on each scaled input, as theirs does. CPSC2018: the benchmark's 5 s cut repeated to 10 s.

Features: ``cls`` (the CLS token after the final LayerNorm: what HeartLang's linear probe reads,
``modeling_finetune.ST_ECGFormerClassifier``) and ``meantok`` (the mean of the non-padding word tokens). Four files
``heartlang_<scaling>_<feature>``; the table keeps the one with the best mean validation AUROC (the D-BETA rule).
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

REPO_DIR = os.path.join(protocol.REPO, "third_party", "baselines", "heartlang", "repo")
sys.path.insert(0, REPO_DIR)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import butter, filtfilt, resample  # noqa: E402

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "HeartLang", "checkpoints", "pretrain",
                          "MIMIC-IV", "checkpoint-200.pth")
FS, MAX_LEN, TOKEN_LEN = 100, 256, 96
BAND = butter(5, [0.67 / (0.5 * FS), 40 / (0.5 * FS)], btype="band")   # mimic_preprocess.py::bandpass_filter
SCALINGS = ("mv", "minmax3")
_TOKENIZER = None


def prepare(x: np.ndarray, scaling: str) -> np.ndarray:
    """[B, 12, 5000] mV at 500 Hz, standard order -> [B, 12, 1000] as HeartLang's MIMIC input (+ optional [-3, 3])."""
    x = resample(x.astype(np.float64), 1000, axis=-1)
    x = filtfilt(*BAND, x, axis=-1)
    if scaling == "minmax3":
        low, high = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
        x = 6 * (x - low) / (high - low + 1e-12) - 3
    return x


def _init() -> None:
    global _TOKENIZER
    from QRSTokenizer import QRSTokenizer   # HeartLang's code
    _TOKENIZER = QRSTokenizer(fs=FS, max_len=MAX_LEN, token_len=TOKEN_LEN, save_path=None, stage=None,
                              used_channels=list(range(12)))


def tokenize(signal: np.ndarray):
    """One record [12, 1000] -> (words [256, 96], lead [256], second [256], beats found)."""
    qrs = _TOKENIZER.qrs_detection(signal)
    words, leads, seconds = _TOKENIZER.qrs_to_sequence(_TOKENIZER.extract_qrs_segments(signal, qrs), qrs)
    return words.astype(np.float32), leads.astype(np.int64), seconds.astype(np.int64), len(qrs)


def load_model(device: torch.device):
    from modeling_pretrain import ST_ECGFormer   # HeartLang's code
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"]
    model = ST_ECGFormer(seq_len=MAX_LEN, time_window=TOKEN_LEN, depth=12, embed_dim=768, heads=8, mlp_dim=1024,
                         dim_head=64, vocab_size=state["lm_head.weight"].shape[0], dropout=0.0, emb_dropout=0.0)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"HeartLang checkpoint does not match ST_ECGFormer: missing {missing}, unexpected {unexpected}")
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="tokenizer processes")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    out = {f"{s}_{f}": {} for s in SCALINGS for f in ("cls", "meantok")}
    with Pool(args.workers, initializer=_init) as pool:
        for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
            positions = np.arange(args.limit) if args.limit else None
            rows, feats, no_beat = [], {k: [] for k in out}, {s: 0 for s in SCALINGS}
            for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
                rows.append(chunk)
                for scaling in SCALINGS:
                    tokens = pool.map(tokenize, list(prepare(x, scaling)), chunksize=8)
                    words, leads, seconds, beats = (np.stack([t[i] for t in tokens]) for i in range(4))
                    no_beat[scaling] += int((beats == 0).sum())
                    with torch.no_grad():
                        lead_t = torch.from_numpy(leads).to(device)
                        h = model(torch.from_numpy(words).to(device), in_chan_matrix=lead_t,
                                  in_time_matrix=torch.from_numpy(seconds).to(device), return_all_tokens=True)
                        real = (lead_t > 0).unsqueeze(-1).float()                     # padding words have lead 0
                        mean = (h[:, 1:] * real).sum(dim=1) / real.sum(dim=1).clamp_min(1)
                    feats[f"{scaling}_cls"].append(h[:, 0].float().cpu().numpy())
                    feats[f"{scaling}_meantok"].append(mean.float().cpu().numpy())
            rows = np.concatenate(rows)
            for k in out:
                out[k][dataset] = (rows, np.concatenate(feats[k]))
                v = out[k][dataset][1]
                print(f"{dataset} {k}: {v.shape}, |x| > 0.99 {np.mean(np.abs(v) > 0.99):.1%}, "
                      f"dims with sd < 0.01 {np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
            print(f"{dataset}: records with no beat found (mv / minmax3): {no_beat['mv']} / {no_beat['minmax3']} of {len(rows)}",
                  flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    for k in out:
        scaling, feature = k.split("_")
        print("->", protocol.save(f"heartlang_{k}" + tail, f"HeartLang (MIMIC pretraining input, {scaling}, {feature})", out[k]))


if __name__ == "__main__":
    main()
