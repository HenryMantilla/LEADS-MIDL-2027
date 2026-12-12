"""PTB-XL indexing and splits.

The label sets for all four tasks are derived once from ``scp_statements.csv``
into the index; the split is the official ``strat_fold`` benchmark split.
Caching, normalisation and loading are shared with the other datasets in
``datasets/common.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import common

TASKS = ("super", "sub", "form", "rhythm")
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = range(1, 9), 9, 10


# --------------------------------------------------------------------- index
def build_index(root: str, output_json: str = "cache/ptbxl/index.json") -> Dict:
    """Index every record and derive the four task label sets from scp_statements."""
    root_path = Path(root)
    database_csv, scp_csv = root_path / "ptbxl_database.csv", root_path / "scp_statements.csv"
    for path in (database_csv, scp_csv):
        if not path.exists():
            raise FileNotFoundError(f"Missing '{path}'. Is PTBXL_ROOT correct?")

    frame = pd.read_csv(database_csv)
    scp = pd.read_csv(scp_csv, index_col=0)

    diagnostic = scp[scp.diagnostic == 1]
    maps = {
        "super": diagnostic["diagnostic_class"].dropna().to_dict(),
        "sub": diagnostic["diagnostic_subclass"].dropna().to_dict(),
    }
    sets = {
        "form": set(scp[scp.form == 1].index),
        "rhythm": set(scp[scp.rhythm == 1].index),
    }

    records: List[Dict] = []
    classes = {task: set() for task in TASKS}

    for _, row in tqdm(frame.iterrows(), total=len(frame), desc="Indexing PTB-XL"):
        codes = list(ast.literal_eval(row["scp_codes"]).keys())
        labels = {
            task: sorted({maps[task][c] for c in codes if c in maps[task]})
            for task in ("super", "sub")
        }
        labels.update(
            {task: sorted({c for c in codes if c in sets[task]}) for task in ("form", "rhythm")}
        )
        for task in TASKS:
            classes[task].update(labels[task])

        relative = row["filename_hr"] if pd.notna(row["filename_hr"]) else row["filename_lr"]
        records.append(
            {
                "record_id": int(row["ecg_id"]),
                "record_path": str((root_path / relative).resolve()),
                "strat_fold": int(row["strat_fold"]),
                "age": float(row["age"]) if pd.notna(row["age"]) else None,
                "sex": int(row["sex"]) if pd.notna(row["sex"]) else None,
                **labels,
            }
        )

    payload = {
        "root": str(root_path.resolve()),
        "num_records": len(records),
        "tasks": {task: sorted(values) for task, values in classes.items()},
        "records": records,
    }
    common.write_index(payload, output_json)

    print("\nIndex summary:")
    for task, values in payload["tasks"].items():
        print(f"  {task.upper():<7}: {len(values):>2} classes -> {values}")
    return payload


def load_index(index_json: str, root: Optional[str] = None) -> Dict:
    if not os.path.exists(index_json):
        if root is None:
            raise FileNotFoundError(f"'{index_json}' not found and no root given to build it.")
        return build_index(root, index_json)
    with open(index_json, "r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------- cache
def load_index(index_json: str, root: Optional[str] = None) -> Dict:
    return common.load_index(index_json, root, build_index)


def build_cache(
    index_json: str,
    cache_dir: str,
    num_leads: int = 12,
    signal_length: int = 5000,
) -> str:
    """Materialise all waveforms into one float16 memmap. Idempotent."""
    return common.build_cache(load_index(index_json)["records"], cache_dir, num_leads, signal_length)


# -------------------------------------------------------------------- splits
def get_splits(
    index_json: str,
    task: str = "super",
    root: Optional[str] = None,
    exclude: Collection[int] = (),
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Official PTB-XL benchmark split: folds 1-8 train, 9 val, 10 test.

    ``exclude`` holds cache rows to leave out (see ``common.cache_failures``).
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASKS)}.")
    payload, records = common.load_records(index_json, root, build_index)
    splits = ([], [], [])
    for record in records:
        fold = record["strat_fold"]
        if fold in TRAIN_FOLDS:
            splits[0].append(record)
        elif fold == VAL_FOLD:
            splits[1].append(record)
        elif fold == TEST_FOLD:
            splits[2].append(record)
    return (*(common.drop_failed(s, exclude) for s in splits), sorted(set(payload["tasks"][task])))


# --------------------------------------------------------------------- loaders
def build_dataset(cfg, records: Sequence[Dict], classes: Sequence[str]) -> common.ECGDataset:
    return common.build_dataset(cfg, records, classes, cfg.data.task)


def eval_loader(cfg, records: Sequence[Dict], classes: Sequence[str], batch_size: Optional[int] = None) -> DataLoader:
    return common.eval_loader(cfg, records, classes, cfg.data.task, batch_size)


def get_dataloaders(cfg, normalize_on_device: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    train_rec, val_rec, test_rec, classes = get_splits(
        cfg.data.index_json, cfg.data.task, cfg.data.root, exclude=common.cache_failures(cfg.data.cache_dir)
    )
    classes = cfg.data.target_classes or classes
    return common.loaders_from_splits(cfg, train_rec, val_rec, test_rec, classes, cfg.data.task, normalize_on_device)
