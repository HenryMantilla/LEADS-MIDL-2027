"""CPSC2018 experiment configuration.

Same single "dx" label space as CSN (see ``config/csn.py``). The one thing
specific to this dataset is ``use_extra``: CPSC2018-Extra is additional,
train-only data with no official evaluation role (see
``datasets/cpsc2018.py``) -- ``False`` reproduces the official CPSC2018
training set alone, ``True`` folds the extra records into train as well.
Toggling it is a config override; it does not require rebuilding the index
or cache, since both are built once over core + extra together.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .base import BaseConfig, DataConfig

CPSC2018_TASKS = ("dx",)


@dataclass
class CPSC2018DataConfig(DataConfig):
    dataset: str = "cpsc2018"
    task: str = "dx"
    root: str = os.environ.get(
        "CPSC2018_ROOT",
        "data/physionet.org/files/challenge-2020/1.0.2/training",
    )
    index_json: str = "cache/cpsc2018/index.json"
    cache_dir: Optional[str] = "cache/cpsc2018"
    target_classes: List[str] = field(default_factory=list)
    use_extra: bool = False

    def validate(self) -> None:
        super().validate()
        if self.task not in CPSC2018_TASKS:
            raise ValueError(f"task must be one of {list(CPSC2018_TASKS)}, got '{self.task}'.")


@dataclass
class CPSC2018Config(BaseConfig):
    data: CPSC2018DataConfig = field(default_factory=CPSC2018DataConfig)

    def validate(self) -> "CPSC2018Config":
        super().validate()
        self.experiment.project_name = "physio-jepa-cpsc2018"
        self.experiment.checkpoint_dir = "checkpoints/cpsc2018"
        return self


def resolve_target_classes(index_json: str, task: str = "dx") -> List[str]:
    if not os.path.exists(index_json):
        return []
    with open(index_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return sorted(set(payload["tasks"][task]))


def get_cpsc2018_config(task: str = "dx", **overrides: Any) -> CPSC2018Config:
    cfg = CPSC2018Config()
    cfg.data.task = task.lower()
    cfg.apply(**overrides)
    cfg.data.target_classes = resolve_target_classes(cfg.data.index_json, cfg.data.task) or cfg.data.target_classes
    return cfg.validate()
