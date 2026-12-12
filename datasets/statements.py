"""Machine-statement targets: which of the ECG cart's diagnostic statements each MIMIC-IV-ECG report contains.

MIMIC-IV-ECG reports (``machine_measurements.csv``, ``report_0`` ... ``report_17``) are the cart's automatic
statements: short fixed phrases such as "sinus rhythm", "left axis deviation", "borderline ecg" (3,061 distinct
ones, median 3 per ECG). The vocabulary is every statement found in at least ``MIN_COUNT`` training ECGs (202 at
1,000, 93 % of all statement mentions; 187 after dropping the ``TECHNICAL`` ones about the recording or the
software), and each ECG gets a multi-hot vector over it.

ECGs with the same report get the same vector, and ECGs that share some statements share those entries. A head
that predicts the vector therefore pulls ECGs with the same report together (the "same report -> similar" idea)
and gives partial credit for partial overlap, without a language model or a pair sampler. This is supervision
by the cart's diagnoses: the pretraining is then weakly supervised, as MERL / D-BETA are.

    python -m datasets.statements   # -> cache/mimic/statements.npy [N, V] uint8 (255 = no report), statements.json

The cutoff was tested (2026-11-06): >= 100 training ECGs (636 statements) -0.42*, >= 10,000 (46) a tie, so 1,000 stays.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Optional, Sequence

import numpy as np
import pandas as pd

STATEMENTS_FILE, STATEMENTS_META = "statements.npy", "statements.json"
MIN_COUNT = 1000   # the main teacher's vocabulary (187 statements)
MISSING = 255
# Statements about the recording or the software, not the heart (2026-11-05): left out of the vocabulary.
TECHNICAL = ("lead s unsuitable for analysis", "report made without knowing", "age not entered", "analysis error",
             "warning data quality", "recording unsuitable for analysis", "suspect arm lead reversal",
             "pacer detection suspended")


def normalise(text: str) -> str:
    """Lower case, punctuation to spaces, single spaces: "Sinus rhythm." and "sinus  rhythm" are one statement."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def report_statements(mimic_root: str, study_ids: Sequence[int]) -> list:
    """The normalised statements of each study's report, in ``study_ids`` order (None if it has no report row)."""
    columns = [f"report_{i}" for i in range(18)]
    frame = pd.read_csv(os.path.join(mimic_root, "machine_measurements.csv"), usecols=["study_id"] + columns, dtype=str)
    by_study = {int(study): tuple(dict.fromkeys(s for s in (normalise(x) for x in row if isinstance(x, str)) if s))
                for study, *row in frame[["study_id"] + columns].itertuples(index=False)}
    return [by_study.get(int(study)) for study in study_ids]


def build_statements(index_json: str, mimic_root: str, cache_dir: str = "cache/mimic",
                     fit_rows: Optional[Sequence[int]] = None) -> str:
    """Write ``<cache_dir>/statements.npy`` (row ``i`` = cache row ``i``); the vocabulary is counted on ``fit_rows``."""
    records = json.load(open(index_json))["records"]
    statements = report_statements(mimic_root, [r["study_id"] for r in records])
    fit = range(len(records)) if fit_rows is None else fit_rows
    counts = Counter(s for row in fit if statements[row] for s in statements[row])
    vocabulary = [s for s, c in counts.most_common() if c >= MIN_COUNT and not any(t in s for t in TECHNICAL)]
    column = {s: i for i, s in enumerate(vocabulary)}
    out = np.zeros((len(records), len(vocabulary)), dtype=np.uint8)
    for row, found in enumerate(statements):
        if found is None:
            out[row] = MISSING
        else:
            out[row, [column[s] for s in found if s in column]] = 1
    path = os.path.join(cache_dir, STATEMENTS_FILE)
    np.save(path, out)
    mentions = sum(counts.values())
    json.dump({"vocabulary": vocabulary, "train_counts": [counts[s] for s in vocabulary], "min_count": MIN_COUNT,
               "num_records": len(records), "share_of_mentions": sum(counts[s] for s in vocabulary) / max(mentions, 1),
               "no_report": int(sum(found is None for found in statements))},
              open(os.path.join(cache_dir, STATEMENTS_META), "w"), indent=1)
    return path


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import get_config
    from datasets import common, mimic
    cfg = get_config("mimic")
    train, _ = mimic.get_splits(cfg.data.index_json, cfg.data.root, val_frac=cfg.data.val_frac, seed=cfg.data.split_seed,
                                exclude=common.cache_failures(cfg.data.cache_dir))
    print(build_statements(cfg.data.index_json, cfg.data.root, cfg.data.cache_dir, [r["cache_index"] for r in train]))
