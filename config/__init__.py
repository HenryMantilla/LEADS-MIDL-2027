"""Single entry point for experiment configuration."""

from typing import Any, Optional

from .base import (
    BaseConfig,
    DataConfig,
    ExperimentConfig,
    MaskingConfig,
    ModelConfig,
    TrainingConfig,
)
from .cpsc2018 import CPSC2018Config, CPSC2018DataConfig, get_cpsc2018_config
from .csn import CSNConfig, CSNDataConfig, get_csn_config
from .meeti import ImageModelConfig, MEETIConfig, MEETIDataConfig, get_meeti_config
from .mimic import MIMICConfig, MIMICDataConfig, get_mimic_config
from .ptb_xl import PTBXLConfig, PTBXLDataConfig, get_ptbxl_config, resolve_target_classes

__all__ = [
    "BaseConfig",
    "DataConfig",
    "ExperimentConfig",
    "MaskingConfig",
    "ModelConfig",
    "TrainingConfig",
    "PTBXLConfig",
    "PTBXLDataConfig",
    "get_ptbxl_config",
    "CSNConfig",
    "CSNDataConfig",
    "get_csn_config",
    "CPSC2018Config",
    "CPSC2018DataConfig",
    "get_cpsc2018_config",
    "MIMICConfig",
    "MIMICDataConfig",
    "get_mimic_config",
    "MEETIConfig",
    "MEETIDataConfig",
    "ImageModelConfig",
    "get_meeti_config",
    "resolve_target_classes",
    "get_config",
]

_BUILDERS = {
    "ptbxl": get_ptbxl_config,
    "csn": get_csn_config,
    "cpsc2018": get_cpsc2018_config,
    "mimic": get_mimic_config,
    "meeti": get_meeti_config,
}


def get_config(dataset: str = "ptbxl", task: Optional[str] = None, **overrides: Any) -> BaseConfig:
    """Build a config for ``dataset``.

    ``task`` defaults to ``None`` so each dataset's own default applies
    (PTB-XL: "super", CSN/CPSC2018: "dx", MIMIC: "none") -- pass it explicitly to override.
    ``overrides`` accepts dotted paths, e.g. ``get_config(**{"training.lr": 1e-4})``.
    """
    key = dataset.lower()
    if key not in _BUILDERS:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {sorted(_BUILDERS)}")
    builder = _BUILDERS[key]
    if task is None:
        return builder(**overrides)
    return builder(task=task, **overrides)
