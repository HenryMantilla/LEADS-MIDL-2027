"""CPSC2018 (China Physiological Signal Challenge 2018) indexing, caching and loading.

Distributed here as part of the PhysioNet/CinC 2020 Challenge training set:
``cpsc_2018/`` (the official CPSC2018 training set, ``A####`` IDs, ~6.8k
records across groups g1-g7) and ``cpsc_2018_extra/`` (~3.5k records CPSC
released later without an official role, ``Q####`` IDs). Like CSN there is
no official train/val/test split, so ``build_index`` freezes one 70/10/20
multilabel-stratified split -- but only over the core ``cpsc_2018`` records.
Extra records are indexed and cached too (tagged ``source="cpsc2018_extra"``)
but always pinned to "train": they were never part of any held-out
evaluation, so letting them leak into val/test would be a label-leakage bug,
not an augmentation.

``cfg.data.use_extra`` (default ``False``) controls at *load* time whether
those extra records are actually included in the training split -- flipping
it is a config override, no re-indexing or re-caching needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import common
from .wfdb_common import assign_splits, parse_header

TASKS = ("dx",)
LABEL_KEY = "dx"
CORE_DIR = "cpsc_2018"
EXTRA_DIR = "cpsc_2018_extra"

# The 9 official CPSC2018 rhythm/morphology classes (SNOMED-CT -> short
# abbreviation). CPSC2018-Extra introduces further codes beyond these 9 that
# have no entry here -- they still index and train fine, just without a
# human-readable name (same "raw code is the source of truth" fallback CSN
# uses for codes missing from its own ConditionNames_SNOMED-CT.csv).
CORE_CLASS_NAMES: Dict[str, str] = {
    "426783006": "Normal",
    "164889003": "AFIB",
    "270492004": "1AVB",
    "164909002": "LBBB",
    "59118001": "RBBB",
    "429622005": "STD",
    "164931005": "STE",
    "284470004": "PAC",
    "164884008": "PVC",
}


# --------------------------------------------------------------------- index
def _index_dir(records_dir: Path, source: str, desc: str) -> List[Dict]:
    hea_paths = sorted(records_dir.rglob("*.hea"))
    records: List[Dict] = []
    for hea_path in tqdm(hea_paths, desc=desc):
        try:
            meta = parse_header(hea_path)
        except (IndexError, ValueError) as exc:
            print(f"-> Skipping malformed header '{hea_path}': {exc}")
            continue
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
                "source": source,
            }
        )
    return records


def build_index(
    root: str,
    output_json: str = "cache/cpsc2018/index.json",
    seed: int = 42,
    include_extra: bool = True,
) -> Dict:
    root_path = Path(root)
    core_dir = root_path / CORE_DIR
    extra_dir = root_path / EXTRA_DIR
    if not core_dir.exists():
        raise FileNotFoundError(f"Missing '{core_dir}'. Is CPSC2018_ROOT correct?")

    records = _index_dir(core_dir, "cpsc2018", "Indexing CPSC2018")
    if not records:
        raise FileNotFoundError(f"No .hea files found under '{core_dir}'.")
    if include_extra and extra_dir.exists():
        records += _index_dir(extra_dir, "cpsc2018_extra", "Indexing CPSC2018-Extra")
    elif not include_extra:
        print(f"-> '--no-extra' given; skipping '{extra_dir}'.")
    else:
        print(f"-> No '{extra_dir}' found; indexing core CPSC2018 only.")

    classes = sorted({code for record in records for code in record["dx"]})
    labels = common.encode_labels(records, classes, LABEL_KEY)
    forced_train = np.array([r["source"] == "cpsc2018_extra" for r in records], dtype=bool)
    splits = assign_splits(labels, forced_train_mask=forced_train, seed=seed)
    for record, split in zip(records, splits):
        record["split"] = split

    payload = {
        "root": str(root_path.resolve()),
        "num_records": len(records),
        "num_core": sum(1 for r in records if r["source"] == "cpsc2018"),
        "num_extra": sum(1 for r in records if r["source"] == "cpsc2018_extra"),
        "tasks": {"dx": classes},
        "class_names": {code: CORE_CLASS_NAMES[code] for code in classes if code in CORE_CLASS_NAMES},
        "records": records,
    }
    common.write_index(payload, output_json)

    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    print(
        f"\nCPSC2018 index: {payload['num_core']} core + {payload['num_extra']} extra records, "
        f"{len(classes)} Dx classes, splits {counts}"
    )
    return payload


def load_index(index_json: str, root: Optional[str] = None) -> Dict:
    return common.load_index(index_json, root, build_index)


# --------------------------------------------------------------------- cache
def build_cache(index_json: str, cache_dir: str, num_leads: int = 12, signal_length: int = 5000) -> str:
    payload = load_index(index_json)
    # skip_errors: a handful of CPSC2018 records have truncated/missing signal files.
    # Aborting the whole build on the first one is worse than caching the rest and
    # dropping them at load time (build_dataset does that via cache_failures).
    return common.build_cache(payload["records"], cache_dir, num_leads, signal_length, skip_errors=True)


# -------------------------------------------------------------------- splits
def get_splits(
    index_json: str,
    task: str = "dx",
    root: Optional[str] = None,
    use_extra: bool = False,
    exclude: Collection[int] = (),
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Frozen 70/10/20 split over core CPSC2018; extra records join train iff ``use_extra``.

    ``exclude`` holds cache rows to leave out (see ``common.cache_failures``);
    it is applied after the split so it never shifts it.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASKS)}.")
    payload, records = common.load_records(index_json, root, build_index)

    buckets: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for record in records:
        if record.get("source") == "cpsc2018_extra" and not use_extra:
            continue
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
        cfg.data.index_json, cfg.data.task, cfg.data.root, use_extra=cfg.data.use_extra,
        exclude=common.cache_failures(cfg.data.cache_dir),
    )
    classes = cfg.data.target_classes or classes
    return common.loaders_from_splits(cfg, train_rec, val_rec, test_rec, classes, LABEL_KEY, normalize_on_device)
