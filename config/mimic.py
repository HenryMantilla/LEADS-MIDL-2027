"""MIMIC-IV-ECG experiment configuration (pretraining only)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, List

from .base import BaseConfig, DataConfig


@dataclass
class MIMICDataConfig(DataConfig):
    dataset: str = "mimic"
    root: str = os.environ.get(
        "MIMIC_ROOT",
        "data/physionet.org/files/mimic-iv-ecg/1.0",
    )
    index_json: str = "cache/mimic/index.json"
    cache_dir: str = "cache/mimic"
    target_classes: List[str] = field(default_factory=list)

    # Patient-level split: val_frac held out, rest goes to train (no test).
    val_frac: float = 0.01
    split_seed: int = 42  # fixed — guarantees same subset across runs

    # Fraction of patients to use (1.0 = full dataset). Useful for quick tests.
    # The subset is drawn deterministically from split_seed, so subset_frac=0.1
    # always picks the same patients regardless of how many times you run.
    subset_frac: float = 1.0

    # MIMIC has no diagnostic task concept; keep the field for interface parity.
    task: str = "none"

    def validate(self) -> None:
        super().validate()
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError("val_frac must be in (0, 1).")
        if not (0.0 < self.subset_frac <= 1.0):
            raise ValueError("subset_frac must be in (0, 1].")


@dataclass
class MIMICConfig(BaseConfig):
    data: MIMICDataConfig = field(default_factory=MIMICDataConfig)

    def validate(self) -> "MIMICConfig":
        super().validate()
        self.experiment.project_name = "physio-jepa-mimic"
        self.experiment.checkpoint_dir = "checkpoints/mimic"
        return self


def get_mimic_config(task: str = "none", **overrides: Any) -> MIMICConfig:
    cfg = MIMICConfig()
    cfg.apply(**overrides)
    return cfg.validate()
