"""PTB-XL experiment configuration.

Task label sets are *not* hardcoded here. They are read from the index JSON
built by ``datasets.ptbxl.build_index``, which derives them from
``scp_statements.csv``. That keeps one source of truth and avoids the
duplicate / stale class lists the previous hardcoded tables contained
("PAC" and "INVT" appeared twice in the form task, which silently created
duplicate label columns).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .base import BaseConfig, DataConfig

PTBXL_TASKS = ("super", "sub", "form", "rhythm")

# Only used as a fallback when the index has not been built yet.
PTBXL_SUPERCLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]


@dataclass
class PTBXLDataConfig(DataConfig):
    dataset: str = "ptbxl"
    task: str = "super"
    root: str = os.environ.get(
        "PTBXL_ROOT", "data/physionet.org/files/ptb-xl/1.0.3"
    )
    index_json: str = "cache/ptbxl/index.json"
    cache_dir: Optional[str] = "cache/ptbxl"
    target_classes: List[str] = field(default_factory=lambda: list(PTBXL_SUPERCLASSES))

    def validate(self) -> None:
        super().validate()
        if self.task not in PTBXL_TASKS:
            raise ValueError(f"task must be one of {list(PTBXL_TASKS)}, got '{self.task}'.")


@dataclass
class PTBXLConfig(BaseConfig):
    data: PTBXLDataConfig = field(default_factory=PTBXLDataConfig)

    def validate(self) -> "PTBXLConfig":
        super().validate()
        self.experiment.project_name = "physio-jepa-ptbxl"
        # Not keyed on ``data.task``: pretraining is label-free, so one encoder
        # serves all four tasks. Only the downstream probe cares about the task.
        self.experiment.checkpoint_dir = "checkpoints/ptbxl"
        return self


def resolve_target_classes(index_json: str, task: str) -> List[str]:
    """Read the class list for ``task`` from the index, deduplicated and sorted."""
    if not os.path.exists(index_json):
        return list(PTBXL_SUPERCLASSES) if task == "super" else []
    with open(index_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return sorted(set(payload["tasks"][task]))


def get_ptbxl_config(task: str = "super", **overrides: Any) -> PTBXLConfig:
    cfg = PTBXLConfig()
    cfg.data.task = task.lower()
    cfg.apply(**overrides)
    cfg.data.target_classes = resolve_target_classes(cfg.data.index_json, cfg.data.task) or cfg.data.target_classes
    return cfg.validate()