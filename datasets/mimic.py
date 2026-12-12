"""MIMIC-IV-ECG indexing and splits (pretraining only).

Signal format matches PTB-XL (12-lead WFDB, 500 Hz, 5000 samples) except
that MIMIC stores aVF before aVL; ``common.read_wfdb`` reorders every record
into ``LEAD_ORDER`` by its header lead names. No structured diagnostic labels are used here -- the dataset is treated as an
unlabelled waveform corpus for self-supervised pretraining, so its loaders
yield an empty label tensor.

Splits are patient-level (by subject_id) so no patient appears in both train
and val. A handful of MIMIC records have malformed headers: the cache build
skips them and records which rows failed, and ``get_dataloaders`` drops those
records rather than training on the zero rows left in their place.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from . import common

VAL_FRAC = 0.01


# --------------------------------------------------------------------- index
def build_index(root: str, output_json: str = "cache/mimic/index.json") -> Dict:
    """Build a record index from ``record_list.csv`` (no label fields)."""
    root_path = Path(root).resolve()
    record_list = root_path / "record_list.csv"
    if not record_list.exists():
        raise FileNotFoundError(f"Missing '{record_list}'. Is MIMIC_ROOT correct?")

    frame = pd.read_csv(record_list)
    frame.columns = [c.strip().lower() for c in frame.columns]
    # ``path`` is relative to the root, e.g. "files/p1000/p10001725/s41420867/41420867".
    record_paths = f"{root_path}/" + frame["path"].astype(str)
    records = [
        {"record_path": path, "subject_id": int(subject), "study_id": int(study)}
        for path, subject, study in zip(record_paths, frame["subject_id"], frame["study_id"])
    ]

    payload = {"root": str(root_path), "num_records": len(records), "records": records}
    common.write_index(payload, output_json, indent=None)  # ~800k records: keep it compact
    print(
        f"\nMIMIC-IV-ECG index: {len(records):,} records across "
        f"{frame['subject_id'].nunique():,} subjects -> {output_json}"
    )
    return payload


def load_index(index_json: str, root: Optional[str] = None) -> Dict:
    return common.load_index(index_json, root, build_index)


# --------------------------------------------------------------------- cache
def build_cache(
    index_json: str,
    cache_dir: str,
    num_leads: int = 12,
    signal_length: int = 5000,
    workers: Optional[int] = None,
) -> str:
    """Write all waveforms into a float16 memmap (~90 GB), skipping unreadable records. Idempotent."""
    records = load_index(index_json)["records"]
    return common.build_cache(records, cache_dir, num_leads, signal_length, skip_errors=True, workers=workers)


# -------------------------------------------------------------------- splits
def get_splits(
    index_json: str,
    root: Optional[str] = None,
    val_frac: float = VAL_FRAC,
    subset_frac: float = 1.0,
    seed: int = 42,
    exclude: Collection[int] = (),
) -> Tuple[List[Dict], List[Dict]]:
    """Patient-level random split (train / val only -- no test for pretraining).

    ``subset_frac`` subsamples patients before splitting, using the same
    ``seed``, so the same fraction always yields the same patients.
    ``exclude`` holds cache rows to leave out (see ``common.cache_failures``);
    it is applied after the patient draw so it never shifts the split.
    """
    _, records = common.load_records(index_json, root, build_index)

    rng = np.random.default_rng(seed)
    subject_ids = np.array(sorted({r["subject_id"] for r in records}))
    rng.shuffle(subject_ids)
    if subset_frac < 1.0:
        subject_ids = subject_ids[: max(1, int(len(subject_ids) * subset_frac))]

    n_val = max(1, int(len(subject_ids) * val_frac))
    val_ids = set(subject_ids[:n_val].tolist())
    active_ids = set(subject_ids.tolist())

    train_rec, val_rec = [], []
    for record in records:
        sid = record["subject_id"]
        if sid in active_ids:
            (val_rec if sid in val_ids else train_rec).append(record)
    train_rec, val_rec = common.drop_failed(train_rec, exclude), common.drop_failed(val_rec, exclude)

    subset_str = f" ({subset_frac * 100:.0f}% of patients)" if subset_frac < 1.0 else ""
    print(f"MIMIC split{subset_str}: train {len(train_rec):,} | val {len(val_rec):,}")
    return train_rec, val_rec


# --------------------------------------------------------------------- loaders
def get_dataloaders(cfg, normalize_on_device: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """``(train, val, val, [])``.

    There is no test split, so the third loader repeats val to keep the
    ``(train, val, test, classes)`` signature every pretraining script
    unpacks; ``classes`` is empty because the corpus is label-free.
    """
    train_rec, val_rec = get_splits(
        cfg.data.index_json,
        cfg.data.root,
        val_frac=cfg.data.val_frac,
        subset_frac=cfg.data.subset_frac,
        seed=cfg.data.split_seed,
        exclude=common.cache_failures(cfg.data.cache_dir),
    )

    def loader(records, batch_size, shuffle):
        dataset = common.build_dataset(cfg, records, [], None, normalize_on_device)
        if getattr(cfg.model, "w_statements", 0.0) > 0:   # the cart's report statements ride in the empty label slot
            from .statements import MISSING, STATEMENTS_FILE   # (python -m datasets.statements)
            found = np.asarray(np.load(os.path.join(cfg.data.cache_dir, STATEMENTS_FILE), mmap_mode="r")[dataset.rows])
            dataset.labels = np.ascontiguousarray(np.where(found == MISSING, np.nan, found), dtype=np.float32)
        return common.make_loader(dataset, cfg, batch_size, shuffle)

    train = loader(train_rec, cfg.data.batch_size, True)
    val = loader(val_rec, cfg.data.batch_size * 2, False)
    return train, val, val, []
