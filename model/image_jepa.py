"""ImageJEPA: learn ECG *image* representations from a frozen *signal* JEPA teacher.

The ECG-Scan idea (Pham et al., 2026) -- an image encoder that inherits a
strong signal encoder's representation, so that at test time an ECG image
alone is enough -- recast as a cross-modal JEPA:

1. A frozen PhysioJEPA teacher (pretrained on MIMIC signals) encodes the full
   12-lead signal into per-patch latents ``[B, 100, D_sig]`` (one per 100 ms).
2. The ViT image encoder sees the whole page.
3. A predictor gets the image tokens plus one query per signal time step --
   all 100 -- and predicts the teacher's latent at each, so it must find by
   itself where on the page each moment is drawn (layout-free: tilted, cropped
   or differently arranged pages work). The loss lives in the teacher's latent
   space; nothing is reconstructed in pixel or voltage space.
4. A global InfoNCE term aligns the pooled image and signal embeddings
   (ECG-Scan's contrastive alignment, with the signal as the partner).

``recover`` runs the same queries over a *full* image and returns predicted
teacher latents at all 100 signal positions: comparing them with the true
teacher latents measures how much of the signal the image encoder recovered, without reconstructing any voltage.

The teacher never changes, so unlike PhysioJEPA there is no EMA branch and no
collapse risk: the targets are fixed. ``diag/target_std`` still reports the
teacher's spread, because a collapsed teacher checkpoint would make the whole
objective meaningless.
"""

from __future__ import annotations

from typing import NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import get_config
from model.jepa import PhysioJEPA
from model.layers import transformer_encoder
from model.lora import apply_lora
from model.masking import isolated_target_mask


class ImageJEPAOutput(NamedTuple):
    pred_latents: torch.Tensor    # [B, 100, D_sig], unit norm (every time step)
    target_latents: torch.Tensor  # [B, 100, D_sig], unit norm
    image_global: torch.Tensor    # [B, align_dim]
    signal_global: torch.Tensor   # [B, align_dim]
    logit_scale: torch.Tensor     # scalar


class Recovery(NamedTuple):
    latents: torch.Tensor          # [B, 100, D_sig] predicted teacher latents from the full image
    image_global: torch.Tensor     # [B, align_dim]
    features: torch.Tensor         # [B, D_img] mean of the encoder's patch tokens (the probe features)


def load_signal_teacher(path: str, device: torch.device) -> PhysioJEPA:
    """Rebuild a PhysioJEPA from its checkpoint's own config, load it, freeze it."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload.get("config", {})
    cfg = get_config("mimic")
    overrides = {f"model.{k}": v for k, v in saved.get("model", {}).items() if hasattr(cfg.model, k)}
    overrides.update({
        f"data.{k}": v for k, v in saved.get("data", {}).items()
        if k in ("patch_size", "signal_length", "num_leads", "normalize")
    })
    cfg.apply(**overrides)
    teacher = PhysioJEPA(cfg)
    teacher.load_state_dict(payload["model_state"])
    teacher.requires_grad_(False)
    return teacher.to(device).eval()


IMAGE_MODEL_FIELDS = ("predictor_dim", "predictor_heads", "predictor_depth", "mlp_ratio", "dropout")   # cfg.model fields ImageJEPA reads


def load_image_jepa(path: str, device: torch.device) -> "ImageJEPA":
    """Rebuild an ImageJEPA (with its frozen teacher) from its checkpoint's own config, for evaluation."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload["config"]
    cfg = get_config("meeti")
    overrides = {f"image.{k}": v for k, v in saved.get("image", {}).items() if hasattr(cfg.image, k)}
    # The image model reads only the predictor fields of ``cfg.model``; the stored teacher fields (patch_embed,
    # attention, ...) are not the teacher's (that comes from its own checkpoint) and are left out.
    overrides.update({f"model.{k}": v for k, v in saved.get("model", {}).items() if k in IMAGE_MODEL_FIELDS})
    overrides.update({f"data.{k}": v for k, v in saved.get("data", {}).items() if k in ("image_height", "image_width")})
    overrides["image.pretrained"] = False  # every encoder weight comes from the checkpoint
    cfg.apply(**overrides)
    model = ImageJEPA(cfg, load_signal_teacher(cfg.image.signal_checkpoint, device))
    for key in ("target_mean", "target_std", "target_group"):   # empty buffers of the clinical-target code the released
        payload["model_state"].pop(key, None)                    # checkpoints were trained with (no targets: size 0)
    model.load_state_dict(payload["model_state"])
    return model.to(device).eval()


class ImageEncoder(nn.Module):
    """timm ViT over the whole page -> its patch tokens.

    Works for plain ViTs with absolute position embeddings (CLIP) and for EVA-style
    ViTs with rotary embeddings and register tokens (DINOv3).

    The patch size must divide the image into one token row per lead and 200 ms
    per column (16 px at 192 x 800).
    """

    def __init__(self, name: str, image_size: Tuple[int, int], pretrained: bool, lora_rank: int, lora_alpha: float) -> None:
        super().__init__()
        import timm

        # Absolute position grids are resampled to image_size; RoPE grids are built for it.
        self.vit = timm.create_model(name, pretrained=pretrained, img_size=image_size, num_classes=0)
        self.grid = tuple(self.vit.patch_embed.grid_size)  # (rows, cols)
        self.num_prefix = self.vit.num_prefix_tokens  # CLS (+ registers)
        self.dim = self.vit.embed_dim
        self.rotary = getattr(self.vit, "rope", None) is not None
        if self.rotary and getattr(self.vit, "rope_mixed", False):
            raise NotImplementedError(f"{name}: depth-mixed RoPE is not supported with token dropping.")
        config = self.vit.pretrained_cfg
        self.register_buffer("pixel_mean", torch.tensor(config.get("mean", (0.5,) * 3)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(config.get("std", (0.5,) * 3)).view(1, 3, 1, 1), persistent=False)
        if lora_rank > 0:
            self.vit.requires_grad_(False)
            apply_lora(self.vit.blocks, lora_rank, lora_alpha)
            self.vit.patch_embed.requires_grad_(True)

    def prepare(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 gray ``[B, H, W]`` or colour ``[B, H, W, 3]`` (kit pages) -> normalised float ``[B, 3, H, W]``."""
        x = images.float().div_(255.0)
        x = x.permute(0, 3, 1, 2) if x.dim() == 4 else x.unsqueeze(1).expand(-1, 3, -1, -1)
        return (x - self.pixel_mean) / self.pixel_std

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """``images`` uint8 ``[B, H, W]`` (or ``[B, H, W, 3]``) -> patch tokens ``[B, rows * cols, D]``."""
        vit = self.vit
        x = vit.patch_embed(self.prepare(images))
        rope = None
        if self.rotary:
            x, rope = vit._pos_embed(x)  # rope: [N_patches, dim], patches only
        else:
            x = vit._pos_embed(x)
        x = vit.norm_pre(x)
        for block in vit.blocks:
            x = block(x, rope=rope) if self.rotary else block(x)
        return vit.norm(x)[:, self.num_prefix :]


class ImageJEPA(nn.Module):
    def __init__(self, cfg, teacher: PhysioJEPA) -> None:
        super().__init__()
        self.cfg = cfg
        data, model_cfg, image_cfg = cfg.data, cfg.model, cfg.image

        self.encoder = ImageEncoder(
            image_cfg.encoder, (data.image_height, data.image_width), image_cfg.pretrained,
            image_cfg.lora_rank, image_cfg.lora_alpha,
        )
        self.rows, self.cols = self.encoder.grid

        self.teacher = teacher
        self.teacher.requires_grad_(False)
        self.num_signal_patches = teacher.num_patches

        # Cross-modal predictor: image tokens -> teacher latents at every time step.
        pred_dim, d_img, d_sig = model_cfg.predictor_dim, self.encoder.dim, teacher.d_model
        self.image_to_pred = nn.Linear(d_img, pred_dim)
        self.image_pos = nn.Parameter(torch.zeros(1, self.rows * self.cols, pred_dim))
        self.signal_pos = nn.Parameter(torch.zeros(1, self.num_signal_patches, pred_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))   # shared base of the time queries (checkpoint key)
        self.predictor = transformer_encoder(
            pred_dim, model_cfg.predictor_heads, model_cfg.predictor_depth, model_cfg.mlp_ratio, model_cfg.dropout
        )
        self.pred_norm = nn.LayerNorm(pred_dim)
        self.pred_to_target = nn.Linear(pred_dim, d_sig)

        # Global alignment heads (CLIP-style InfoNCE).
        self.image_head = nn.Linear(d_img, image_cfg.align_dim)
        self.signal_head = nn.Linear(d_sig, image_cfg.align_dim)
        # Fixed temperature (see config: a learned one destabilised training).
        self.register_buffer("logit_scale", torch.tensor(1.0 / image_cfg.align_temperature), persistent=False)

        for tensor in (self.image_pos, self.signal_pos, self.mask_token):
            nn.init.trunc_normal_(tensor, std=0.02)

    def train(self, mode: bool = True) -> "ImageJEPA":
        super().train(mode)
        self.teacher.eval()  # frozen: never in train mode
        return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def _predict(self, context: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        sequence = torch.cat([context, queries], dim=1)
        mask = isolated_target_mask(context.size(1), queries.size(1), context.device)
        return self.pred_norm(self.predictor(sequence, mask=mask))[:, context.size(1) :]

    def forward(self, images: torch.Tensor, signals: torch.Tensor) -> ImageJEPAOutput:
        """The whole page -> the teacher's latent at every time step."""
        with torch.no_grad():
            teacher_latents = self.teacher.encode_target(signals)  # [B, 100, D_sig], unit norm
        batch, steps = images.size(0), self.num_signal_patches
        tokens = self.encoder(images)
        predicted = self._predict(self.image_to_pred(tokens) + self.image_pos, self._time_queries(batch))
        return ImageJEPAOutput(
            pred_latents=F.normalize(self.pred_to_target(predicted[:, :steps]), dim=-1),
            target_latents=teacher_latents,
            image_global=self.image_head(tokens.mean(dim=1)),
            signal_global=self.signal_head(teacher_latents.mean(dim=1)),
            logit_scale=self.logit_scale,
        )

    def _time_queries(self, batch: int) -> torch.Tensor:
        """One query per signal time step (all of them)."""
        return self.mask_token.expand(batch, self.num_signal_patches, -1) + self.signal_pos

    @torch.no_grad()
    def recover(self, images: torch.Tensor) -> Recovery:
        """Full image -> predicted teacher latents at every signal position, global embedding, mean patch token."""
        tokens = self.encoder(images)
        pooled = tokens.mean(dim=1)
        steps = self.num_signal_patches
        predicted = self._predict(self.image_to_pred(tokens) + self.image_pos, self._time_queries(images.size(0)))
        latents = F.normalize(self.pred_to_target(predicted[:, :steps]).float(), dim=-1)
        return Recovery(latents, self.image_head(pooled), pooled)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Image token features over the full image ``[B, rows * cols, D_img]``."""
        return self.encoder(images)
