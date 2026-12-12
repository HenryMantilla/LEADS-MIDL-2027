"""Linear-probe transfer under distribution shift: MERL's Table 2 / D-BETA's Table 4.

A linear probe is trained on one dataset (the *source*, 100 % of its training split, MERL's split files) and,
unchanged, scored on another dataset's *test* split (the *target*). Nothing is fitted on the target. The two label
sets are matched with D-BETA's Appendix Table 11 (= MERL's): ``MATCHES`` below, copied as published; a source
class matched to "None" there is left out.

Each table row matches one class of the left dataset to one or more classes of the right one. Both directions
are scored on the left classes (the coarser side):

* left -> right (e.g. PTB-XL super -> CPSC2018): the probe's own output for the left class, against
  "any of the matched right classes" in the target's labels;
* right -> left (e.g. CPSC2018 -> PTB-XL super): the highest probe output among the matched right classes,
  against the target's own left class. The papers do not say how they score these directions; MERL's code
  says only "compute the metric across the overlapped categories".

Probe: the benchmark's linear probe (frozen encoder, mean-pooled and standardised features, Adam lr 1e-3, weight
decay 1e-4, batch 128, 200 epochs). Two numbers per direction:

* ``best_val``: the target AUROC at the epoch with the best *source* validation macro AUROC (no target label
  is used for anything but the score: our protocol);
* ``max_test``: the best target AUROC over epochs (the published linear-probe protocol; selection on the target
  test set, comparable with the published rows only).

Macro AUROC over the matched classes, mean over probe seeds; 95 % interval from 1000 resamples of the target test
records (``merl_linear_probe.bootstrap_weights``). CPSC2018 follows the benchmark: MERL's first 5 s, repeated to
10 s, for signals; the first 10 s (``--cpsc-full``) for pages, which is all the stored kit pages hold.

Ours and the baselines run through the same code: ``--features`` probes
a baseline's saved features (``benchmarks/features/baselines/``, the same files as the in-domain table) and
``--cpsc-features`` swaps in its CPSC2018 features at 10 s; ``--cpsc-full`` gives a signal checkpoint CPSC2018's
first 10 s, as the paper table; ``--statement-scores concat`` appends the 187 statement scores (the headline row).
Each run also saves its bootstrap replicates (``shift_<tag>_bootstrap.npz``, per direction ``classes`` [resample,
class] and ``present``) for paired comparisons: the resamples depend only on the target test set, so they are
shared by every model.

    python benchmarks/domain_shift.py --checkpoint <signal.pt> --tag <name> [--cpsc-full] [--statement-scores concat]
    python benchmarks/domain_shift.py --image-checkpoint <image.pt> --layout kitrgb --tag <name>
    python benchmarks/domain_shift.py --features <name>.npz --cpsc-features <name>_cpsc10s.npz --tag <name>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn

import merl_linear_probe as bench

# D-BETA Appendix Table 11 (from MERL): left class -> matched right classes. "None" rows are left out:
# PTB-XL super -> CPSC2018 has no HYP and no MI.
MATCHES: Dict[Tuple[str, str], Dict[str, List[str]]] = {
    ("ptbxl_super", "cpsc2018"): {
        "NORM": ["NORM"], "CD": ["1AVB", "CRBBB", "CLBBB"], "STTC": ["STE", "STD"],
    },
    ("ptbxl_super", "csn"): {
        "HYP": ["RVH", "LVH"], "NORM": ["SR"], "CD": ["2AVB", "2AVB1", "1AVB", "AVB", "LBBB", "RBBB", "STDD"],
        "MI": ["MI"], "STTC": ["STTC", "STE", "TWO", "STTU", "QTIE", "TWC"],
    },
    ("cpsc2018", "csn"): {
        "AFIB": ["AFIB"], "VPC": ["VPB"], "NORM": ["SR"], "1AVB": ["1AVB"], "CRBBB": ["RBBB"], "STE": ["STE"],
        "PAC": ["APB"], "CLBBB": ["LBBB"], "STD": ["STE", "STTC", "STTU", "STDD"],
    },
}
SOURCES = ("ptbxl_super", "cpsc2018", "csn")
DIRECTIONS = (("ptbxl_super", "cpsc2018"), ("ptbxl_super", "csn"), ("cpsc2018", "ptbxl_super"),
              ("cpsc2018", "csn"), ("csn", "ptbxl_super"), ("csn", "cpsc2018"))   # D-BETA Table 4's column order
NAMES = {"ptbxl_super": "PTBXL-Super", "cpsc2018": "CPSC2018", "csn": "CSN"}
# D-BETA Table 4, in DIRECTIONS order. Linear probes on 100 % of the source (the eSSL rows), or zero-shot.
PUBLISHED = {
    "TS-TCC (linear, 100 %)": (71.32, 75.16, 58.47, 68.34, 61.55, 64.48),
    "ST-MEM (linear, 100 %)": (76.12, 84.50, 62.27, 75.19, 73.05, 64.66),
    "MERL (zero-shot)": (88.21, 78.01, 76.77, 76.56, 74.15, 82.86),
    "D-BETA (zero-shot)": (72.09, 79.11, 77.12, 82.91, 76.24, 80.10),
}


def matched(source: str, target: str) -> List[Tuple[str, List[str], List[str]]]:
    """``(class, source columns, target columns)`` per scored class: the score is the max over the source columns,
    the label "any of" the target columns."""
    if (source, target) in MATCHES:
        return [(name, [name], targets) for name, targets in MATCHES[(source, target)].items()]
    return [(name, sources, [name]) for name, sources in MATCHES[(target, source)].items()]


def merge(scores: np.ndarray, columns: List[List[int]], how) -> np.ndarray:
    return np.stack([how(scores[:, c], axis=1) for c in columns], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Linear-probe transfer under distribution shift (D-BETA Table 4)")
    parser.add_argument("--checkpoint", default=None, help="signal PhysioJEPA checkpoint")
    parser.add_argument("--image-checkpoint", default=None, help="ImageJEPA checkpoint (probed on stored kit pages)")
    parser.add_argument("--features", default=None, help="saved features of a baseline (benchmarks/features/baselines)")
    parser.add_argument("--cpsc-features", default=None, help="with --features: saved CPSC2018 features that replace "
                        "the ones in --features (the _cpsc10s file: CPSC2018's first 10 s)")
    parser.add_argument("--cpsc-full", action="store_true", help="signal checkpoint: CPSC2018's first 10 s "
                        "(default: MERL's 5 s repeated to 10 s)")
    parser.add_argument("--statement-scores", default="off", choices=["off", "concat"],
                        help="signal checkpoint: mean token + its 187 statement scores (the paper's headline feature)")
    parser.add_argument("--statement-branch", default="context", choices=["context", "target"],
                        help="encoder the statement head reads: context (as trained) or target = the EMA encoder, so the "
                             "statement row runs one encoder")
    parser.add_argument("--layout", default="kitrgb", choices=list(bench.KIT_LAYOUTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128, help="feature extraction batch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", default="benchmarks/results")
    args = parser.parse_args()
    if sum(map(bool, (args.checkpoint, args.image_checkpoint, args.features))) != 1:
        parser.error("give exactly one of --checkpoint, --image-checkpoint, --features")
    if args.cpsc_features and not args.features:
        parser.error("--cpsc-features needs --features")
    if (args.cpsc_full or args.statement_scores != "off") and not args.checkpoint:
        parser.error("--cpsc-full and --statement-scores are for a signal checkpoint")
    # What build_encoder reads: mean-pooled features.
    image = bool(args.image_checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_ids, specs = bench.load_specs(list(SOURCES))
    if args.features:   # as merl_linear_probe --features
        stored = dict(np.load(args.features))
        if args.cpsc_features:
            stored.update({k: v for k, v in np.load(args.cpsc_features).items() if k.startswith("cpsc2018/")})
        feats = {d: ({int(r): i for i, r in enumerate(stored[f"{d}/rows"])},
                     torch.from_numpy(stored[f"{d}/x"].astype(np.float32)))
                 for d in {spec["dataset"] for spec in specs.values()}}
        kind = f"saved features: {stored['kind']}" + (", CPSC2018 at 10 s" if args.cpsc_features else "")
        cpsc_5s = not args.cpsc_features
    else:
        transform, embed, kind = bench.build_encoder(args, device)
        cpsc_5s = not (image or args.cpsc_full)
        feats = bench.encode_records(specs, transform, embed, device, args.batch_size, args.workers, cpsc_full=not cpsc_5s)
    print(f"Encoder: {kind} | CPSC2018 {'first 5 s repeated' if cpsc_5s else 'first 10 s'} | device {device}", flush=True)

    def split(task: str, name: str) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Features, labels (all of the task's classes) and cache rows of one split."""
        spec = specs[task]
        frame = spec["frames"][name]
        rows = spec["row"](frame)
        found = rows.notna().to_numpy()
        kept = rows[found].to_numpy(dtype=np.int64)
        position, x_all = feats[spec["dataset"]]
        labels = frame.loc[found, spec["classes"]].to_numpy(dtype=np.float32)
        return x_all[[position[int(r)] for r in kept]].float(), labels, kept

    tests = {task: split(task, "test") for task in SOURCES}
    plans = {}
    for source, target in DIRECTIONS:
        classes = matched(source, target)
        source_cols = [[specs[source]["classes"].index(c) for c in s] for _, s, _ in classes]
        target_cols = [[specs[target]["classes"].index(c) for c in t] for _, _, t in classes]
        truth = merge(tests[target][1], target_cols, np.max)   # "any of" on 0 / 1 labels
        plans[(source, target)] = {"names": [n for n, _, _ in classes], "source_cols": source_cols, "truth": truth}

    results: Dict[str, Dict] = {}
    replicates: Dict[str, np.ndarray] = {}
    for source in SOURCES:
        (xtr, ytr, _), (xva, yva, _) = split(source, "train"), split(source, "val")
        mean, std = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
        scale = lambda x: ((x - mean) / std).to(device)
        xtr, xva = scale(xtr), scale(xva)
        targets = [t for s, t in DIRECTIONS if s == source]
        xte = {t: scale(tests[t][0]) for t in targets}
        ytr_d = torch.from_numpy(ytr).to(device)
        per_seed = {t: [] for t in targets}
        for seed in args.seeds:
            torch.manual_seed(seed)
            head = nn.Linear(xtr.size(1), ytr.shape[1]).to(device)
            optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = nn.BCEWithLogitsLoss()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            scores_of = lambda x: torch.sigmoid(head(x)).detach().cpu().numpy()
            best_val, at_best, max_test = -1.0, {}, {t: 0.0 for t in targets}
            for _ in range(args.epochs):
                head.train()
                for batch in torch.randperm(len(xtr), generator=generator).split(128):
                    batch = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss_fn(head(xtr[batch]), ytr_d[batch]).backward()
                    optimizer.step()
                head.eval()
                with torch.no_grad():
                    val = bench.macro_auc(yva, scores_of(xva))
                    merged = {t: merge(scores_of(xte[t]), plans[(source, t)]["source_cols"], np.max) for t in targets}
                for t in targets:
                    max_test[t] = max(max_test[t], bench.macro_auc(plans[(source, t)]["truth"], merged[t]))
                if val > best_val:
                    best_val, at_best = val, merged
            for t in targets:
                plan = plans[(source, t)]
                per_seed[t].append({"best_val": bench.macro_auc(plan["truth"], at_best[t]), "max_test": max_test[t],
                                    "source_val": best_val, "per_class": bench.class_auc(plan["truth"], at_best[t]),
                                    "scores": at_best[t]})
            print(f"{NAMES[source]} probe, seed {seed}: source val {best_val:.2f} | " + " | ".join(
                f"-> {NAMES[t]} {per_seed[t][-1]['best_val']:.2f} (max {per_seed[t][-1]['max_test']:.2f})" for t in targets),
                flush=True)
        for t in targets:
            plan, runs = plans[(source, t)], per_seed[t]
            truth = torch.from_numpy(plan["truth"]).to(device)
            weights = torch.from_numpy(bench.bootstrap_weights(f"shift_{t}", len(truth), args.bootstrap)).to(device)
            classes = torch.stack([bench.weighted_auc(truth, torch.from_numpy(r["scores"]).to(device), weights)
                                   for r in runs]).mean(dim=0).cpu().numpy()           # [N, C], mean over probe seeds
            positives = plan["truth"].sum(axis=0).astype(int)
            present = (positives > 0) & (positives < len(truth))
            replicates[f"{source}->{t}/classes"], replicates[f"{source}->{t}/present"] = classes, present
            mean_sd = lambda key: (float(np.mean([r[key] for r in runs])), float(np.std([r[key] for r in runs])))
            results[f"{source}->{t}"] = {
                "source": source, "target": t, "classes": plan["names"], "test_records": int(len(truth)),
                "test_positives": dict(zip(plan["names"], map(int, positives))),
                "best_val": mean_sd("best_val"), "max_test": mean_sd("max_test"), "source_val": mean_sd("source_val"),
                "ci95": bench.interval(bench.macro_replicates(classes, present)),
                "per_class": {n: float(np.nanmean([r["per_class"][i] for r in runs])) for i, n in enumerate(plan["names"])},
                "matches": {n: {"source": [specs[source]["classes"][c] for c in cols], "target": tc}
                            for n, cols, (_, _, tc) in zip(plan["names"], plan["source_cols"], matched(source, t))},
            }

    os.makedirs(args.out_dir, exist_ok=True)
    payload = {"tag": args.tag, "encoder": kind, "checkpoint": args.checkpoint or args.image_checkpoint,
               "features": args.features, "cpsc_features": args.cpsc_features, "statement_scores": args.statement_scores,
               "layout": args.layout if image else None, "seeds": args.seeds, "epochs": args.epochs,
               "cpsc_first_5s": cpsc_5s, "results": results}
    np.savez(os.path.join(args.out_dir, f"shift_{args.tag}_bootstrap.npz"), **replicates)
    with open(os.path.join(args.out_dir, f"shift_{args.tag}.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    columns = [f"{NAMES[s]} → {NAMES[t]}" for s, t in DIRECTIONS]
    lines = [f"**{args.tag}** ({kind}): linear probe on 100 % of the source, scored unchanged on the target test set; "
             "classes matched with D-BETA Table 11. Macro AUROC, mean of probe seeds "
             f"{', '.join(map(str, args.seeds))}; [95 % interval over target test records].", "",
             "| | " + " | ".join(columns) + " | Mean |", "|---|" + "---|" * (len(columns) + 1)]
    ours = [results[f"{s}->{t}"] for s, t in DIRECTIONS]
    lines.append("| this model, best source-val epoch | " + " | ".join(
        f"{r['best_val'][0]:.2f} [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]" for r in ours)
        + f" | {np.mean([r['best_val'][0] for r in ours]):.2f} |")
    lines.append("| this model, max over epochs (published protocol) | " + " | ".join(f"{r['max_test'][0]:.2f}" for r in ours)
                 + f" | {np.mean([r['max_test'][0] for r in ours]):.2f} |")
    for name, values in PUBLISHED.items():
        lines.append(f"| {name}, as published | " + " | ".join(f"{v:.2f}" for v in values) + f" | {np.mean(values):.2f} |")
    lines += ["", "Per class (best source-val epoch):", ""]
    for (s, t), r in zip(DIRECTIONS, ours):
        lines.append(f"- {NAMES[s]} → {NAMES[t]} ({r['test_records']:,} test records): " + ", ".join(
            f"{n} {v:.1f} (n+ {r['test_positives'][n]})" for n, v in r["per_class"].items()))
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, f"shift_{args.tag}.md"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
