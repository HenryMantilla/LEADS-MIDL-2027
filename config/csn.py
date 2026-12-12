"""CSN (Chapman-Shaoxing) experiment configuration.

Single label space (raw SNOMED-CT Dx codes, multi-label) -- there is no
PTB-XL-style super/sub/form/rhythm hierarchy here, so ``task`` only ever
takes the one value ``"dx"``. As with PTB-XL, the class list is read from
the index JSON built by ``datasets.csn.build_index`` rather than hardcoded.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .base import BaseConfig, DataConfig

CSN_TASKS = ("dx",)


@dataclass
class CSNDataConfig(DataConfig):
    dataset: str = "csn"
    task: str = "dx"
    root: str = os.environ.get(
        "CSN_ROOT", "data/physionet.org/files/ecg-arrhythmia/1.0.0"
    )
    index_json: str = "cache/csn/index.json"
    cache_dir: Optional[str] = "cache/csn"
    target_classes: List[str] = field(default_factory=list)

    def validate(self) -> None:
        super().validate()
        if self.task not in CSN_TASKS:
            raise ValueError(f"task must be one of {list(CSN_TASKS)}, got '{self.task}'.")


@dataclass
class CSNConfig(BaseConfig):
    data: CSNDataConfig = field(default_factory=CSNDataConfig)

    def validate(self) -> "CSNConfig":
        super().validate()
        self.experiment.project_name = "physio-jepa-csn"
        self.experiment.checkpoint_dir = "checkpoints/csn"
        return self


def resolve_target_classes(index_json: str, task: str = "dx") -> List[str]:
    """Read the Dx class list from the index, deduplicated and sorted."""
    if not os.path.exists(index_json):
        return []
    with open(index_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return sorted(set(payload["tasks"][task]))


def get_csn_config(task: str = "dx", **overrides: Any) -> CSNConfig:
    cfg = CSNConfig()
    cfg.data.task = task.lower()
    cfg.apply(**overrides)
    cfg.data.target_classes = resolve_target_classes(cfg.data.index_json, cfg.data.task) or cfg.data.target_classes
    return cfg.validate()
