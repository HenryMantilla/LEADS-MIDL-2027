"""CSN (Chapman-Shaoxing arrhythmia) indexing, caching and loading.

45,152 raw WFDB records (``WFDBRecords/<xx>/<yyy>/*.hea``+``.mat``), each
labelled with one or more SNOMED-CT Dx codes -- a flat pool released for the
PhysioNet/CinC 2020 Challenge with no official train/val/test split. Unlike
PTB-XL's ``strat_fold`` column, the split here has to be created: ``build_index``
assigns one 70/10/20 multilabel-stratified partition and freezes it into the
index JSON (``record["split"]``), so re-running training later reads back the
exact same partition instead of resampling it.

Header parsing and split assignment are shared with CPSC2018 in
``datasets/wfdb_common.py``; caching and loading with every dataset in
``datasets/common.py``. This module only knows CSN's directory layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from torch.utils.data import DataLoader
from tqdm import tqdm

from . import common
from .wfdb_common import assign_splits, load_condition_names, parse_header

TASKS = ("dx",)
LABEL_KEY = "dx"


# --------------------------------------------------------------------- index
def build_index(root: str, output_json: str = "cache/csn/index.json", seed: int = 42) -> Dict:
    root_path = Path(root)
    records_dir = root_path / "WFDBRecords"
    if not records_dir.exists():
        raise FileNotFoundError(f"Missing '{records_dir}'. Is CSN_ROOT correct?")

    hea_paths = sorted(records_dir.rglob("*.hea"))
    if not hea_paths:
        raise FileNotFoundError(f"No .hea files found under '{records_dir}'.")

    name_map = load_condition_names(root_path)

    records: List[Dict] = []
    classes = set()
    skipped = 0
    for hea_path in tqdm(hea_paths, desc="Indexing CSN"):
        try:
            meta = parse_header(hea_path)
        except (IndexError, ValueError) as exc:
            print(f"-> Skipping malformed header '{hea_path}': {exc}")
            skipped += 1
            continue
        classes.update(meta["dx"])
        records.append(
            {
                "record_id": hea_path.stem,
                "record_path": str(hea_path.with_suffix("")),
                "age": meta["age"],
                "sex": meta["sex"],
                "dx": meta["dx"],
                "num_leads": meta["num_leads"],
                "sampling_rate": meta["sampling_rate"],
                "raw_signal_length": meta["signal_length"],
            }
        )

    classes = sorted(classes)
    labels = common.encode_labels(records, classes, LABEL_KEY)
    splits = assign_splits(labels, seed=seed)
    for record, split in zip(records, splits):
        record["split"] = split

    payload = {
        "root": str(root_path.resolve()),
        "num_records": len(records),
        "tasks": {"dx": classes},
        "class_names": {code: name_map[code] for code in classes if code in name_map},
        "records": records,
    }
    common.write_index(payload, output_json)

    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    print(f"\nCSN index: {len(records)} records, {len(classes)} Dx classes, splits {counts}")
    if skipped:
        print(f"   ({skipped} malformed header(s) skipped)")
    return payload


def load_index(index_json: str, root: Optional[str] = None) -> Dict:
    return common.load_index(index_json, root, build_index)


# --------------------------------------------------------------------- cache
def build_cache(index_json: str, cache_dir: str, num_leads: int = 12, signal_length: int = 5000) -> str:
    payload = load_index(index_json)
    # skip_errors: a handful of CSN records have truncated/missing signal files.
    # Aborting the whole build on the first one is worse than caching the rest and
    # dropping them at load time (build_dataset does that via cache_failures).
    return common.build_cache(payload["records"], cache_dir, num_leads, signal_length, skip_errors=True)


# -------------------------------------------------------------------- splits
def get_splits(
    index_json: str, task: str = "dx", root: Optional[str] = None, exclude: Collection[int] = ()
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Frozen 70/10/20 split read back from the index JSON's ``record["split"]``.

    ``exclude`` holds cache rows to leave out (see ``common.cache_failures``);
    it is applied after the split so it never shifts it.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASKS)}.")
    payload, records = common.load_records(index_json, root, build_index)

    buckets: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for record in records:
        buckets[record["split"]].append(record)
    train, val, test = (common.drop_failed(buckets[s], exclude) for s in ("train", "val", "test"))
    return train, val, test, sorted(set(payload["tasks"][task]))


# --------------------------------------------------------------------- loaders
def build_dataset(cfg, records: Sequence[Dict], classes: Sequence[str]) -> common.ECGDataset:
    return common.build_dataset(cfg, records, classes, LABEL_KEY)


def eval_loader(cfg, records: Sequence[Dict], classes: Sequence[str], batch_size: Optional[int] = None) -> DataLoader:
    return common.eval_loader(cfg, records, classes, LABEL_KEY, batch_size)


def get_dataloaders(cfg, normalize_on_device: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    train_rec, val_rec, test_rec, classes = get_splits(
        cfg.data.index_json, cfg.data.task, cfg.data.root, exclude=common.cache_failures(cfg.data.cache_dir)
    )
    classes = cfg.data.target_classes or classes
    return common.loaders_from_splits(cfg, train_rec, val_rec, test_rec, classes, LABEL_KEY, normalize_on_device)
