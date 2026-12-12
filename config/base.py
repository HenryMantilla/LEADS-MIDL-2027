"""Configuration primitives shared by every PhysioJEPA experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# The teacher's input and encoder (one option each; older variants were removed for the release).
NORMALIZATION_MODES = frozenset({"center"})
PATCH_EMBEDS = frozenset({"kors_amp"})
ATTENTIONS = frozenset({"local_global"})


@dataclass
class ExperimentConfig:
    project_name: str = "physio-jepa"
    run_name: str = "ptbxl"
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda"
    seed: int = 42
    amp: bool = True
    use_wandb: bool = True
    log_interval: int = 25
    group: str = ""  # wandb run group (ablations); empty = none


@dataclass
class DataConfig:
    dataset: str = "ptbxl"
    root: str = ""
    index_json: str = "cache/ptbxl/index.json"
    cache_dir: Optional[str] = "cache"
    task: str = "super"
    target_classes: List[str] = field(default_factory=list)

    batch_size: int = 64
    num_workers: int = 8

    num_leads: int = 12
    signal_length: int = 5000
    sampling_rate: int = 500
    patch_size: int = 50

    # "center" removes each lead's offset and keeps millivolts (the kors_amp embedding scales the record itself).
    normalize: str = "center"

    @property
    def num_patches(self) -> int:
        """Number of tokens produced by the patch embedding (VCG is 3-channel,
        so tokens are temporal only -- there is no per-lead token axis)."""
        return self.signal_length // self.patch_size

    def validate(self) -> None:
        if self.signal_length % self.patch_size:
            raise ValueError(
                f"signal_length ({self.signal_length}) must be divisible by "
                f"patch_size ({self.patch_size})."
            )
        if self.normalize not in NORMALIZATION_MODES:
            raise ValueError(f"normalize must be one of {sorted(NORMALIZATION_MODES)}.")


@dataclass
class ModelConfig:
    encoder_dim: int = 256
    encoder_depth: int = 6
    encoder_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    predictor_dim: int = 128
    predictor_depth: int = 4
    predictor_heads: int = 4
    # Block target->target attention so masked queries cannot copy each other.
    isolate_targets: bool = True
    # Signal tokenizer: "kors_amp" projects the 12 leads onto the 3D VCG (Kors) before patching and adds each
    # token's absolute size in mV (data.normalize="center": the embedding does the record scaling).
    patch_embed: str = "kors_amp"
    # Encoder attention: "local_global" (VGGT-style alternation: odd layers see only tokens within
    # local_window patches, even layers the whole record). Predictor: global.
    attention: str = "local_global"
    local_window: int = 5
    # Machine-statement target (datasets/statements.py, 2026-11-05): a linear head on the mean visible token
    # predicts which of the cart's 187 report statements the ECG has; BCE. ECGs with the same report get the same
    # target, so it pulls them together. Uses the cart's diagnoses: weak supervision. Main teacher: w_statements 1.0.
    w_statements: float = 0.0
    num_statements: int = 0
    # Weight of the JEPA latent-prediction loss (the "statements without the JEPA loss"
    # ablation). 1.0 everywhere else; 0 = the encoder learns from the statement loss alone (same masking,
    # same head, same schedule: one change).
    w_jepa: float = 1.0

    def validate(self) -> None:
        if self.patch_embed not in PATCH_EMBEDS:
            raise ValueError(f"model.patch_embed must be one of {sorted(PATCH_EMBEDS)}.")
        if self.attention not in ATTENTIONS:
            raise ValueError(f"model.attention must be one of {sorted(ATTENTIONS)}.")
        if self.local_window < 1:
            raise ValueError("model.local_window must be >= 1 patch.")
        if self.encoder_dim % self.encoder_heads:
            raise ValueError("encoder_dim must be divisible by encoder_heads.")
        if self.predictor_dim % self.predictor_heads:
            raise ValueError("predictor_dim must be divisible by predictor_heads.")


@dataclass
class MaskingConfig:
    mask_ratio: float = 0.40
    # Signal JEPA: random multi-block masking (model/masking.py).
    block_width: int = 7  # smoothing kernel of the block scores; larger -> longer contiguous blocks

    def validate(self) -> None:
        # 0 = nothing hidden: the image student only (plain distillation from the whole page);
        # the signal JEPA refuses it (model/jepa.py).
        if not 0.0 <= self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in [0, 1).")
        if self.block_width % 2 == 0:
            raise ValueError("block_width must be odd so padding stays symmetric.")


@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 3e-4
    min_lr_ratio: float = 0.01
    warmup_ratio: float = 0.05   # fraction of *total optimizer steps*, not epochs
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    base_momentum: float = 0.996
    final_momentum: float = 0.9999
    # Artifact robustness (model/ecg_noise.py): share of training ECGs whose *student* input gets
    # synthetic baseline wander / motion / EMG / power-line noise at an SNR drawn from
    # [artifact_snr_min, artifact_snr_max] dB; the EMA teacher always sees the clean ECG. 0 = off.
    artifact_p: float = 0.0
    artifact_snr_min: float = 0.0
    artifact_snr_max: float = 24.0

    def validate(self) -> None:
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1).")
        if not 0.0 <= self.artifact_p <= 1.0 or self.artifact_snr_min > self.artifact_snr_max:
            raise ValueError("training.artifact_p must be in [0, 1] and artifact_snr_min <= artifact_snr_max.")


@dataclass
class BaseConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "BaseConfig":
        for section in (self.data, self.model, self.masking, self.training):
            section.validate()
        return self

    def apply(self, **overrides: Any) -> "BaseConfig":
        """Apply dotted overrides, e.g. cfg.apply(**{"training.lr": 1e-4})."""
        for key, value in overrides.items():
            if value is None:
                continue
            section_name, _, attr = key.rpartition(".")
            target = getattr(self, section_name) if section_name else self
            if not hasattr(target, attr):
                raise AttributeError(f"Unknown config field '{key}'.")
            setattr(target, attr, value)
        return self.validate()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)