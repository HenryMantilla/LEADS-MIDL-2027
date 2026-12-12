"""MELP (Wang et al., ICML 2025): frozen ECG encoder -> benchmark features. Run with MELP's own venv:

    third_party/baselines/melp/venv/bin/python benchmarks/baselines/melp_features.py [--limit N] [--cpsc-full]

Weights and model code: checkpoints/comparison_models/MELP (the released Hugging Face repo fuyingw/MELP_Encoder, the
encoder behind the paper's tables; ``modeling_MELP_Encoder.py`` read 2026-11-16 and loaded from that local copy only).
Its backbone is a wav2vec2-CMSC transformer from the authors' fairseq-signals fork (``fairseq_signals_backbone``,
installed in the venv from github.com/fuying-wang/fairseq-signals); MELP's repo is third_party/baselines/melp/repo.

Input exactly as MELP's downstream code (repo src/melp/datasets/finetune_dataset.py, checked 2026-11-16): 500 Hz,
10 s, each record min-max scaled to [0, 1] over all leads, then aVL and aVF swapped into MIMIC-IV-ECG's order
(I, II, III, aVR, aVF, aVL, V1-V6; the README says the same). So no lead-order or scaling choice is left open.
CPSC2018: the benchmark's 5 s cut repeated to 10 s (MELP zero-pads, as MERL).

Features, both from one pass; the table keeps the one with the better mean validation AUROC (the D-BETA rule):
* ``melp_probe``: ``ext_ecg_emb``, MELP's own linear-probe feature (attention pool of 14 queries -> LayerNorm ->
  mean over the queries), 256-d (repo src/melp/models/ssl_finetuner.py reads it);
* ``melp_meantok``: the mean of the transformer's output tokens, 768-d (the rule every other model follows).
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

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "MELP")
MIMIC_ORDER = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]   # standard order -> MIMIC's (aVF before aVL)


def load_model(device: torch.device):
    from transformers import AutoModel
    model, info = AutoModel.from_pretrained(CHECKPOINT, trust_remote_code=True, local_files_only=True,
                                            torch_dtype=torch.float32, output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    if problems:
        raise SystemExit(f"MELP checkpoint does not match its model code: {problems}")
    return model.float().to(device).eval().ecg_encoder   # ECGFMModel: ecg_encoder (wav2vec2-CMSC) + poolers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s -> <name>_cpsc10s")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    melp = load_model(device)

    out = {"probe": {}, "meantok": {}}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, probe, meantok = [], [], []
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
            x = np.ascontiguousarray(protocol.minmax(x)[:, MIMIC_ORDER])
            with torch.no_grad():
                ecg = torch.from_numpy(x).to(device)
                tokens = melp.ecg_encoder(source=ecg, mask=False, features_only=True)
                if tokens.get("padding_mask") is not None and tokens["padding_mask"].any():
                    raise SystemExit("MELP returned padded tokens; a plain mean would include them")
                meantok.append(tokens["x"].mean(dim=1).float().cpu().numpy())
                probe.append(melp.ext_ecg_emb(ecg).float().cpu().numpy())
            rows.append(chunk)
        rows = np.concatenate(rows)
        out["probe"][dataset], out["meantok"][dataset] = (rows, np.concatenate(probe)), (rows, np.concatenate(meantok))
        for name in out:
            v = out[name][dataset][1]
            print(f"{dataset} {name}: {v.shape}, |x| > 0.99 {np.mean(np.abs(v) > 0.99):.1%}, "
                  f"dims with sd < 0.01 {np.mean(v.std(axis=0) < 0.01):.1%}", flush=True)
    tail = ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    print("->", protocol.save("melp_probe" + tail, "MELP (released encoder, min-max, MIMIC lead order, its ext_ecg_emb)", out["probe"]))
    print("->", protocol.save("melp_meantok" + tail, "MELP (released encoder, min-max, MIMIC lead order, mean output token)",
                              out["meantok"]))


if __name__ == "__main__":
    main()
