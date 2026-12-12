"""Dataset pipelines: indexing, caching, and dataloaders.

Four datasets, each in its own module. The labelled ones share one shape
(``build_index``, ``build_cache``, ``load_index``, ``get_splits``,
``build_dataset``, ``eval_loader``, ``get_dataloaders``);
everything they have in common -- cache, ``ECGDataset``, loaders -- lives in
``common``:

* ``ptbxl``    -- official ``strat_fold``-based split.
* ``csn``      -- Chapman-Shaoxing; frozen 70/10/20 split (no official one).
* ``cpsc2018`` -- CPSC2018 (+ optional CPSC2018-Extra, train-only); frozen
  70/10/20 split over the core set.
* ``mimic``    -- MIMIC-IV-ECG; unlabelled, pretraining only (patient-level
  train/val split, optional ``subset_frac``). Only ``get_dataloaders`` applies.

One-off prep scripts (``prepare_*.py``) import a dataset module directly.
``build_dataset``/``eval_loader``/``get_dataloaders``/``get_splits`` are also
re-exported here as thin dispatchers keyed on ``cfg.data.dataset`` (or an
explicit ``dataset=`` kwarg for ``get_splits``, which takes raw paths rather
than a config) so pretrain/eval scripts stay dataset-agnostic.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import common, cpsc2018, csn, mimic, ptbxl
from .common import ECGDataset, to_device
from .ptbxl import build_cache, build_index, load_index

_MODULES = {"ptbxl": ptbxl, "csn": csn, "cpsc2018": cpsc2018, "mimic": mimic}
_PRETRAIN_ONLY = frozenset({"mimic"})


def _module_for(dataset: str, labelled: bool = True):
    if dataset not in _MODULES:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {sorted(_MODULES)}")
    if labelled and dataset in _PRETRAIN_ONLY:
        raise ValueError(f"'{dataset}' is unlabelled and only supports pretraining (get_dataloaders).")
    return _MODULES[dataset]


def build_dataset(cfg, records: Sequence[Dict], classes: Sequence[str]):
    return _module_for(cfg.data.dataset).build_dataset(cfg, records, classes)


def eval_loader(cfg, records: Sequence[Dict], classes: Sequence[str], batch_size: Optional[int] = None):
    return _module_for(cfg.data.dataset).eval_loader(cfg, records, classes, batch_size)


def get_dataloaders(cfg, normalize_on_device: bool = False):
    """Pass ``normalize_on_device=True`` only if every batch goes through ``to_device``."""
    return _module_for(cfg.data.dataset, labelled=False).get_dataloaders(cfg, normalize_on_device)


def get_splits(
    index_json: str,
    task: str = "super",
    root: Optional[str] = None,
    dataset: str = "ptbxl",
    **kwargs: Any,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """``exclude=common.cache_failures(cfg.data.cache_dir)`` drops records that failed to cache."""
    module = _module_for(dataset)
    exclude = kwargs.get("exclude", ())
    if dataset == "cpsc2018":
        return module.get_splits(index_json, task, root, use_extra=kwargs.get("use_extra", False), exclude=exclude)
    return module.get_splits(index_json, task, root, exclude=exclude)


__all__ = [
    "ECGDataset",
    "build_cache",
    "build_dataset",
    "build_index",
    "eval_loader",
    "get_dataloaders",
    "get_splits",
    "load_index",
    "to_device",
    "common",
    "cpsc2018",
    "csn",
    "mimic",
    "ptbxl",
]
