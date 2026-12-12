"""Shared pipeline for raw-WFDB, SNOMED-Dx-labelled ECG datasets (CSN, CPSC2018).

Unlike PTB-XL, these datasets ship as a flat pool of WFDB records with no
CSV database and no official train/val/test partition -- each record is just
a ``.hea``/``.mat`` pair whose header carries ``#Age``, ``#Sex`` and
``#Dx: code1,code2,...`` (SNOMED-CT) comment fields. ``csn.py`` and
``cpsc2018.py`` each parse their own directory layout into a list of record
dicts; this module holds what they share on top of that (header parsing,
SNOMED names, split assignment). Caching and loading are generic and live in
``datasets/common.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SPLIT_RATIOS = (0.70, 0.10, 0.20)  # train, val, test


# --------------------------------------------------------------------- header
def parse_header(hea_path: Path) -> Dict:
    """Parse one WFDB ``.hea`` file: signal spec line plus Age/Sex/Dx comments."""
    lines = hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
    spec = lines[0].split()
    num_leads, sampling_rate, signal_length = int(spec[1]), int(spec[2]), int(spec[3])

    age: Optional[float] = None
    sex: Optional[int] = None
    dx: List[str] = []
    for line in lines[1:]:
        stripped = line.lstrip("#").strip()
        lowered = stripped.lower()
        if lowered.startswith("age:"):
            value = stripped.split(":", 1)[1].strip()
            try:
                age = float(value)
            except ValueError:
                age = None
        elif lowered.startswith("sex:"):
            value = stripped.split(":", 1)[1].strip().lower()
            sex = 1 if value.startswith("m") else 0 if value.startswith("f") else None
        elif lowered.startswith("dx:"):
            value = stripped.split(":", 1)[1].strip()
            dx = [code.strip() for code in value.split(",") if code.strip() and code.strip().lower() != "unknown"]

    return {
        "num_leads": num_leads,
        "sampling_rate": sampling_rate,
        "signal_length": signal_length,
        "age": age,
        "sex": sex,
        "dx": dx,
    }


def load_condition_names(root: Path) -> Dict[str, str]:
    """Best-effort SNOMED-CT code -> short acronym lookup from ``ConditionNames_SNOMED-CT.csv``.

    Cosmetic only: labels are always keyed by the raw SNOMED code (robust
    across datasets that don't ship this file), this just adds a human-
    readable ``class_names`` map to the index JSON when it is available.
    """
    path = root / "ConditionNames_SNOMED-CT.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [c.strip() for c in frame.columns]
    acronym_col = next((c for c in frame.columns if "acronym" in c.lower()), frame.columns[0])
    code_col = next(c for c in frame.columns if "snomed" in c.lower())
    return {str(row[code_col]): str(row[acronym_col]) for _, row in frame.iterrows()}


# --------------------------------------------------------------------- splits
def assign_splits(
    labels: np.ndarray,
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = 42,
    forced_train_mask: Optional[np.ndarray] = None,
) -> List[str]:
    """Multilabel-stratified train/val/test assignment, frozen once into the index.

    ``forced_train_mask`` marks records (e.g. CPSC2018-Extra) that must land
    in train regardless of stratification -- they have no official
    val/test role, so they're excluded from the split computation and simply
    default to "train".
    """
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    train_frac, val_frac, test_frac = ratios
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    n = labels.shape[0]
    forced_train_mask = np.zeros(n, dtype=bool) if forced_train_mask is None else forced_train_mask
    splittable = np.where(~forced_train_mask)[0]
    splits = np.full(n, "train", dtype=object)

    sub_labels = labels[splittable]
    splitter1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_pos, test_pos = next(splitter1.split(np.zeros((len(splittable), 1)), sub_labels))
    splits[splittable[test_pos]] = "test"

    val_within = val_frac / (train_frac + val_frac)
    splitter2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_within, random_state=seed)
    tv_labels = sub_labels[train_val_pos]
    _, val_pos = next(splitter2.split(np.zeros((len(train_val_pos), 1)), tv_labels))
    splits[splittable[train_val_pos[val_pos]]] = "val"

    return splits.tolist()
