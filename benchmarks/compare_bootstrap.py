"""Paired bootstrap comparison of two benchmark runs: is A really better than B?

``merl_linear_probe.py`` scores every run on the same 1,000 resamples of the
test records and saves the resampled AUROCs (``<tag>_bootstrap.npz``). Here
the two runs are subtracted resample by resample, which gives a 95 % interval
for the *difference* ``A - B``. Because both models are scored on the same
resampled records, the part of the test-set noise they share cancels, so this
interval is much tighter than comparing the two runs' own intervals (two
overlapping intervals do not mean "no difference").

A difference is called clear ("*") when its interval excludes 0. With 18
cells, about one would do so by chance even between equal models, so read the
rows for the averages first.

``--metric auprc`` compares macro AUPRC instead of AUROC. By default only
the labels with enough positive test records are averaged (the
``--min-test-positives`` both runs were benchmarked with), as the position
paper recommends; ``--labels all`` averages every label, as the literature does.

    python benchmarks/compare_bootstrap.py image_clean_multilead teacher_multilead
    python benchmarks/compare_bootstrap.py A B --metric auprc --labels clean
    python benchmarks/compare_bootstrap.py A B --classes cpsc2018   # per-class rows for one task
    python benchmarks/compare_bootstrap.py A B --minus C D   # (A - B) - (C - D): does a change cost A's model more?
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

from merl_linear_probe import LABEL_SETS, METRICS, REPLICATE_KEY, cell_value, macro_replicates, results_mask


def load(out_dir: str, tag: str) -> Tuple[Dict, Dict[str, np.ndarray]]:
    with open(os.path.join(out_dir, f"{tag}.json"), "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    path = os.path.join(out_dir, f"{tag}_bootstrap.npz")
    if "bootstrap" not in payload or not os.path.exists(path):
        raise SystemExit(f"{tag} has no bootstrap replicates: rerun merl_linear_probe.py for it (without --bootstrap 0).")
    return payload, dict(np.load(path))


def row(name: str, a: float, b: float, diff: np.ndarray) -> str:
    diff = diff[np.isfinite(diff)]
    low, high = np.percentile(diff, [2.5, 97.5])
    clear = "*" if low > 0 or high < 0 else ""
    return f"| {name} | {a:.2f} | {b:.2f} | {a - b:+.2f} | {low:+.2f} to {high:+.2f} | {clear} |"


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap difference between two benchmark runs")
    parser.add_argument("a", help="tag of run A")
    parser.add_argument("b", help="tag of run B")
    parser.add_argument("--metric", default="auroc", choices=list(METRICS))
    parser.add_argument("--labels", default="clean", choices=list(LABEL_SETS),
                        help="only labels with enough positive test records ('clean', the default), or all labels")
    parser.add_argument("--classes", nargs="+", default=[], metavar="TASK", help="also list every class of these tasks")
    parser.add_argument("--minus", nargs=2, default=None, metavar=("C", "D"),
                        help="difference of differences, (A - B) - (C - D), on the same paired resamples: e.g. A, B = the new "
                        "model on two kinds of page and C, D = the old model on the same two")
    parser.add_argument("--out-dir", default="benchmarks/results")
    parser.add_argument("--out", default=None, help="markdown file (default: <out-dir>/compare_<a>_vs_<b>[_<metric>_<labels>].md)")
    args = parser.parse_args()

    tags = [args.a, args.b] + list(args.minus or [])
    runs = [load(args.out_dir, tag) for tag in tags]
    (pa, ra), (pb, rb) = runs[0], runs[1]
    settings = lambda payload: {k: payload["bootstrap"][k] for k in ("resamples", "seed", "level")}
    if any(settings(payload) != settings(pa) for payload, _ in runs[1:]):
        raise SystemExit("The runs used different bootstrap settings (resamples / seed); they are not paired.")
    key_of = REPLICATE_KEY[args.metric]
    for tag, (payload, reps) in zip(tags, runs):
        if "means" not in payload or not any(k.endswith("/" + key_of) for k in reps):
            raise SystemExit(f"{tag} was benchmarked before AUPRC / rare-label support was added: rerun merl_linear_probe.py for it.")
    tasks = [t for t in pa["results"] if all(t in payload["results"] for payload, _ in runs[1:])]
    cells: List[Tuple[str, str]] = []
    for task in tasks:
        if any(not np.array_equal(ra[f"{task}/test_rows"], reps[f"{task}/test_rows"]) for _, reps in runs[1:]):
            raise SystemExit(f"{task}: the runs were tested on different records; they are not paired.")
        cells += [(task, ratio) for ratio in pa["results"][task]
                  if ratio.endswith("%") and all(ratio in payload["results"][task] for payload, _ in runs[1:])]
    for task in tasks:
        if args.labels == "clean" and any(payload["results"][task]["min_test_positives"] != pa["results"][task]["min_test_positives"]
                                          for payload, _ in runs[1:]):
            raise SystemExit(f"{task}: the runs used different --min-test-positives.")
    point = lambda payload, task, ratio: cell_value(payload["results"][task][ratio], args.metric, args.labels)[0]
    key = lambda task, ratio: f"{task}/{ratio[:-1]}"
    # Macro replicates of the chosen metric over the chosen labels, rebuilt from the per-class replicates.
    macro = lambda payload, reps, task, ratio: macro_replicates(reps[f"{key(task, ratio)}/{key_of}"], results_mask(payload["results"][task], args.labels))
    da = {c: macro(pa, ra, *c) for c in cells}
    db = {c: macro(pb, rb, *c) for c in cells}
    if args.minus:
        return difference_of_differences(args, tags, runs, tasks, cells, point, macro)

    described = "all labels" if args.labels == "all" else "labels with >= {} test positives".format(pa["results"][tasks[0]]["min_test_positives"])
    lines = [f"A = {args.a}, B = {args.b}. Test @ best val, macro {args.metric.upper()}, {described}. Interval: 95 % of "
             f"{pa['bootstrap']['resamples']} paired test-set resamples of A - B; * = it excludes 0.", "",
             "| | A | B | A - B | 95 % CI of A - B | |", "|---|---|---|---|---|---|"]
    ratios = sorted({ratio for _, ratio in cells}, key=lambda r: int(r[:-1]))
    groups = [("mean of all cells", cells)] + [(f"mean at {ratio}", [c for c in cells if c[1] == ratio]) for ratio in ratios]
    groups += [(f"mean of {task}", [c for c in cells if c[0] == task]) for task in tasks]
    for name, members in groups:
        mean = lambda payload: float(np.mean([point(payload, *c) for c in members]))
        diff = np.mean([da[c] - db[c] for c in members], axis=0)
        lines.append(row(f"**{name}**", mean(pa), mean(pb), diff))
    for task, ratio in cells:
        lines.append(row(f"{task} {ratio}", point(pa, task, ratio), point(pb, task, ratio), da[(task, ratio)] - db[(task, ratio)]))
    for task in args.classes:
        for ratio in (r for t, r in cells if t == task):
            per_class = "per_class" if args.metric == "auroc" else "per_class_auprc"
            ca, cb = pa["results"][task][ratio][per_class], pb["results"][task][ratio][per_class]
            for index, name in enumerate(ca):
                if ca[name] is not None and cb.get(name) is not None:
                    support = pa["results"][task]["test_positives"][name]
                    lines.append(row(f"{task} {ratio}: {name} (n={support})", ca[name], cb[name],
                                     ra[f"{key(task, ratio)}/{key_of}"][:, index] - rb[f"{key(task, ratio)}/{key_of}"][:, index]))
    text = "\n".join(lines)
    suffix = "" if (args.metric, args.labels) == ("auroc", "clean") else f"_{args.metric}_{args.labels}"
    out = args.out or os.path.join(args.out_dir, f"compare_{args.a}_vs_{args.b}{suffix}.md")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    clear = sum(line.endswith("| * |") for line in lines[4 + len(groups):4 + len(groups) + len(cells)])
    print(f"\n{clear} of {len(cells)} cells have an interval that excludes 0. -> {out}")


def difference_of_differences(args, tags, runs, tasks, cells, point, macro) -> None:
    """``--minus C D``: (A - B) - (C - D) per resample, with its 95 % interval."""
    reps = [{c: macro(payload, r, *c) for c in cells} for payload, r in runs]
    lines = [f"(A - B) - (C - D) with A = {tags[0]}, B = {tags[1]}, C = {tags[2]}, D = {tags[3]}. Test @ best val, macro "
             f"{args.metric.upper()}, labels: {args.labels}. Interval: 95 % of {runs[0][0]['bootstrap']['resamples']} paired "
             "test-set resamples; * = it excludes 0.", "",
             "| | A - B | C - D | (A - B) - (C - D) | 95 % CI | |", "|---|---|---|---|---|---|"]
    ratios = sorted({ratio for _, ratio in cells}, key=lambda r: int(r[:-1]))
    groups = [("mean of all cells", cells)] + [(f"mean at {ratio}", [c for c in cells if c[1] == ratio]) for ratio in ratios]
    groups += [(f"mean of {task}", [c for c in cells if c[0] == task]) for task in tasks]
    rows = [(f"**{name}**", members) for name, members in groups] + [(f"{t} {r}", [(t, r)]) for t, r in cells]
    for name, members in rows:
        mean = lambda i: float(np.mean([point(runs[i][0], *c) for c in members]))
        diff = np.mean([(reps[0][c] - reps[1][c]) - (reps[2][c] - reps[3][c]) for c in members], axis=0)
        diff = diff[np.isfinite(diff)]
        low, high = np.percentile(diff, [2.5, 97.5])
        first, second = mean(0) - mean(1), mean(2) - mean(3)
        lines.append(f"| {name} | {first:+.2f} | {second:+.2f} | {first - second:+.2f} | {low:+.2f} to {high:+.2f} | "
                     f"{'*' if low > 0 or high < 0 else ''} |")
    text = "\n".join(lines)
    suffix = "" if (args.metric, args.labels) == ("auroc", "clean") else f"_{args.metric}_{args.labels}"
    out = args.out or os.path.join(args.out_dir, f"compare_{tags[0]}_vs_{tags[1]}_minus_{tags[2]}_vs_{tags[3]}{suffix}.md")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    clear = sum(line.endswith("| * |") for line in lines[4 + len(groups):])
    print(f"\n{clear} of {len(cells)} cells have an interval that excludes 0. -> {out}")


if __name__ == "__main__":
    main()
