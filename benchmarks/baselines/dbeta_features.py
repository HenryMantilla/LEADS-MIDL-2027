"""D-BETA (Pham et al., ICML 2025): frozen ECG encoder -> benchmark features. Run with D-BETA's own venv:

    HF_HOME=third_party/baselines/dbeta/hf_cache third_party/baselines/dbeta/venv/bin/python \
        benchmarks/baselines/dbeta_features.py [--limit N]

Model code: D-BETA's repo (third_party/baselines/dbeta/repo, models/dbeta.py + configs/config.json), weights
checkpoints/comparison_models/D-BETA/pytorch_model.bin (the released checkpoint). Building the model also loads
flan-t5-base (its text tower, not used for ECG features) into the isolated HF_HOME above.
Feature = ``models/processor.py::get_ecg_feats``: the 768-d unimodal ECG pooler output, as the README recommends.
Input: 500 Hz, 10 s, 12 leads in the standard order. The scaling is not documented for the downstream tasks: the
pretraining config has ``normalize: false`` (raw signal), and the MERL benchmark code D-BETA reports on scales each
record to [0, 1]. Both are written (``dbeta_mv``, ``dbeta_minmax``); the table uses the one with the better
validation AUROC (decided before looking at test). CPSC2018: the benchmark's 5 s cut repeated to 10 s.

``--feature mean_tokens``: the README feature is saturated (CLS -> linear -> tanh: 77.6 % of the
values at |x| > 0.99 on PTB-XL, 25 % of the dims nearly constant), so the mean of the encoder's output tokens (CLS
left out, before the projection and the tanh pooler) is probed as well, min-max input only (the scaling the table
already uses; mV vs min-max differed by 0.06). Written as ``dbeta_minmax_meantok``; the table keeps whichever D-BETA
feature has the better validation AUROC, the same rule as for the scaling.

``--lead-order mimic``: D-BETA was pretrained on MIMIC-IV-ECG, whose files store aVF before aVL,
and neither its paper nor its code says whether the leads were put into the standard order (its CODE-15 notebook
passes the file's order, which there is standard). This swaps the benchmark's aVL and aVF (positions 4 and 5)
before the model, nothing else; written as ``<name>_mimicorder``, kept only if it wins on validation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

REPO_DIR = os.path.join(protocol.REPO, "third_party", "baselines", "dbeta", "repo")
sys.path.insert(0, REPO_DIR)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from models.dbeta import DBETA  # noqa: E402  (D-BETA's code)
from models.processor import get_ecg_feats  # noqa: E402

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "D-BETA", "pytorch_model.bin")
PRETRAINING_HEADS = ("mlm_head", "mim_head", "itm_head")
MIMIC_ORDER = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]   # standard order -> MIMIC's (aVF before aVL)


def mean_token_feats(model, ecgs: torch.Tensor) -> torch.Tensor:
    """The encoder path of ``get_ecg_feats`` up to its output tokens, then their mean (the CLS token left out)."""
    tokens, padding_mask = model.ecg_encoder.get_embeddings(ecgs, padding_mask=None)
    if padding_mask is not None and padding_mask.any():
        raise SystemExit("D-BETA returned padded tokens; a plain mean would include them")
    cls_emb = model.class_embedding.repeat((len(tokens), 1, 1))
    out = model.ecg_encoder.get_output(torch.cat([cls_emb, tokens], dim=1), padding_mask)
    return out[:, 1:].mean(dim=1)


def load_model(device: torch.device):
    """The released checkpoint in D-BETA's own model code, pretraining heads removed (also read by
    figures/attention_baselines.py, so both measure the same model)."""
    with open(os.path.join(REPO_DIR, "configs", "config.json"), "r", encoding="utf-8") as handle:
        cfg = SimpleNamespace(**json.load(handle)["model"])
    model = DBETA(cfg)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    state.pop("ecg_encoder.mask_emb", None)
    model.remove_pretraining_modules()
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if not k.startswith(PRETRAINING_HEADS)]
    if missing or unexpected:
        raise SystemExit(f"D-BETA checkpoint does not match the repo's model: missing {missing}, unexpected {unexpected}")
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s (shorter records repeated): the information a kit page holds -> <name>_cpsc10s")
    parser.add_argument("--feature", default="pooler", choices=("pooler", "mean_tokens"),
                        help="pooler = README's get_ecg_feats (mv + minmax); mean_tokens = mean output token (minmax only)")
    parser.add_argument("--lead-order", default="standard", choices=("standard", "mimic"),
                        help="mimic = swap aVL and aVF, the order of MIMIC-IV-ECG's files (D-BETA's pretraining data)")
    parser.add_argument("--signals-root", default=None, metavar="DIR",
                        help="digitized pages (2026-11-25): <DIR>/<dataset>/signals.npy instead of the cache, every dataset "
                             "at 10 s as the page holds it (no separate _cpsc10s run) -> <name>_<--digitizer>")
    parser.add_argument("--digitizer", default=None, help="with --signals-root: the name's suffix, e.g. opendigitizer")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    scalings = {"mv": lambda x: x, "minmax": protocol.minmax}
    feats = get_ecg_feats
    if args.feature == "mean_tokens":
        scalings, feats = {"minmax": protocol.minmax}, mean_token_feats
    features = {name: {} for name in scalings}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, xs = [], {name: [] for name in scalings}
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions,
                                         signals_root=args.signals_root):
            if args.lead_order == "mimic":
                x = np.ascontiguousarray(x[:, MIMIC_ORDER])
            for name, scale in scalings.items():
                with torch.no_grad():
                    xs[name].append(feats(model, torch.from_numpy(scale(x)).to(device)).float().cpu().numpy())
            rows.append(chunk)
        for name in scalings:
            features[name][dataset] = (np.concatenate(rows), np.concatenate(xs[name]))
        values = features["minmax"][dataset][1]
        print(f"{dataset}: {values.shape}, min-max input: |x| > 0.99 {np.mean(np.abs(values) > 0.99):.1%}, "
              f"dims with sd < 0.01 {np.mean(values.std(axis=0) < 0.01):.1%}", flush=True)
    order, said = ("_mimicorder", ", MIMIC lead order") if args.lead_order == "mimic" else ("", "")
    tail = (order + ("_cpsc10s" if args.cpsc_full else "") + (f"_{args.digitizer}" if args.signals_root else "")
            + (f"_limit{args.limit}" if args.limit else ""))
    if args.feature == "mean_tokens":
        print("->", protocol.save("dbeta_minmax_meantok" + tail,
                                  f"D-BETA (released weights, min-max input, mean output token{said})", features["minmax"]))
        return
    print("->", protocol.save("dbeta_mv" + tail, f"D-BETA (released weights, raw mV input{said})", features["mv"]))
    print("->", protocol.save("dbeta_minmax" + tail, f"D-BETA (released weights, min-max input{said})", features["minmax"]))


if __name__ == "__main__":
    main()
