"""Image student configuration: ECG-Image-Kit pages of MIMIC-IV-ECG records + the frozen MIMIC signal teacher."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .mimic import MIMICConfig, MIMICDataConfig


@dataclass
class MEETIDataConfig(MIMICDataConfig):
    """Signals, index and split are MIMIC's; the image cache adds the pages."""

    dataset: str = "meeti"
    # Training pages: ECG-Image-Kit colour pages of every MIMIC-IV-ECG record (benchmarks/kit_images.py training).
    image_cache_dir: str = "cache/kit_rgb"
    # 192 x 800 = a 12 x 50 grid of 16 px ViT tokens (on the 3 x 4 page: 3 token rows per printed row).
    image_height: int = 192
    image_width: int = 800

    def validate(self) -> None:
        super().validate()
        if self.image_height % 16 or self.image_width % 16:
            raise ValueError("image_height and image_width must be multiples of the ViT patch (16).")


@dataclass
class ImageModelConfig:
    # timm name. CLIP ViT-B/16: patch 16 fits the 12 x 50 lead-by-200 ms grid of 192 x 800 exactly; it is also
    # ECG-Scan's backbone, so the comparison isolates objective and recipe.
    encoder: str = "vit_base_patch16_clip_224.openai"
    pretrained: bool = True
    # LoRA on the ViT blocks (0 = fine-tune the whole encoder). The patch
    # embedding stays trainable either way: ECG traces are 1-2 px lines, far
    # from the natural-image statistics its filters were fit to.
    lora_rank: int = 16
    lora_alpha: float = 32.0
    # Frozen signal teacher: a PhysioJEPA checkpoint pretrained on MIMIC (pretrain/pretrain_jepa.py). Its own data
    # settings (e.g. normalize) are read from the checkpoint.
    signal_checkpoint: str = "checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_art_stmt_pred8_mask0.7_lr3e-4_ep10.pt"
    # Global image<->signal InfoNCE on top of the latent prediction.
    w_align: float = 0.1
    align_dim: int = 256
    # Fixed InfoNCE temperature: a learnable one (CLIP-style) sharpened once in-batch retrieval saturated, and single
    # hard negatives then produced gradient norms that damaged the shared encoder.
    align_temperature: float = 0.1
    # LR multiplier for the pretrained ViT's trainable parts (LoRA, patch
    # embedding) relative to the freshly initialised heads and predictor.
    encoder_lr_scale: float = 0.3
    # Colour kit pages are degraded once, when drawn (ECG-Scan-style); this light colour / contrast variation
    # (model/augment.py::ColourJitter) varies them between epochs.
    colour_jitter: float = 1.0


@dataclass
class MEETIConfig(MIMICConfig):
    data: MEETIDataConfig = field(default_factory=MEETIDataConfig)
    image: ImageModelConfig = field(default_factory=ImageModelConfig)

    def validate(self) -> "MEETIConfig":
        super().validate()
        self.experiment.project_name = "physio-jepa-meeti"
        self.experiment.checkpoint_dir = "checkpoints/meeti"
        return self


def get_meeti_config(task: str = "none", **overrides: Any) -> MEETIConfig:
    cfg = MEETIConfig()
    # ~5 passes over the ~800k pairs, about ECG-Scan's budget (50k steps x 80).
    cfg.training.epochs = 5
    cfg.apply(**overrides)
    return cfg.validate()
