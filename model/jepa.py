"""1D Joint-Embedding Predictive Architecture (I-JEPA) for 12-lead ECG.

The recipe, following I-JEPA:

1. An EMA **target encoder** encodes the *full*, unmasked signal under
   ``no_grad`` -- target latents are read off at the masked positions.
2. A **context encoder** sees only the visible (context) patches.
3. A **predictor** takes the context representations plus learnable mask
   tokens carrying the *target* positional embeddings, and predicts the target
   encoder's latents at those positions.

Nothing is reconstructed in signal space; the objective lives entirely in
latent space (see ``losses/loss.py::JEPALoss``).
"""

from __future__ import annotations

import copy
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.base import BaseConfig
from constants import kors_tensor
from model.layers import LocalGlobalEncoder, transformer_encoder
from model.masking import BlockMasker


class JEPAOutput(NamedTuple):
    pred_latents: torch.Tensor    # [B, T_tgt, D]
    target_latents: torch.Tensor  # [B, T_tgt, D]
    target_idx: Optional[torch.Tensor] = None       # [B, T_tgt] masked patch positions
    statement_pred: Optional[torch.Tensor] = None   # [B, num_statements] logits from the student's visible tokens (w_statements > 0)


class KorsAmplitudePatchEmbed(nn.Module):
    """Project the 12 collinear leads onto the orthogonal 3D VCG basis (Kors), patch in time, plus every token's size in mV.

    The input arrives in mV with only each lead's DC offset removed (``data.normalize="center"``). The shape branch
    divides the record by one robust scale (inter-lead ratios survive, as Kors needs) and patches the VCG; since
    that scale and the token LayerNorm hide absolute amplitude (an ST shift of 0.05 or 0.3 mV), a zero-initialised
    linear map adds, per token, the peak-to-peak and mean level of each VCG axis in mV (asinh-compressed, 0.1 mV
    units) and the log of the record scale.
    """

    def __init__(self, patch_size: int, d_model: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.register_buffer("kors", kors_tensor())
        self.proj = nn.Conv1d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_model)
        self.amplitude = nn.Linear(7, d_model)
        nn.init.zeros_(self.amplitude.weight)
        nn.init.zeros_(self.amplitude.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 12, L] in mV, DC removed
        flat = x.float().abs().flatten(1)
        scale = (flat.median(dim=1).values * 1.4826).clamp_min(1e-3)           # one robust scale per record
        vcg = torch.einsum("ij,bjl->bil", self.kors.to(x.dtype), x)            # [B, 3, L] mV
        shape = self.norm(self.proj(vcg / scale.to(vcg.dtype)[:, None, None]).transpose(1, 2))
        b, axes, length = vcg.shape
        patches = vcg.float().view(b, axes, length // self.patch_size, self.patch_size)
        size = torch.cat([patches.amax(-1) - patches.amin(-1), patches.mean(-1)], dim=1).transpose(1, 2)  # [B, T, 6]
        size = torch.asinh(size / 0.1)
        log_scale = torch.log(scale)[:, None, None].expand(-1, size.size(1), 1)
        return shape + self.amplitude(torch.cat([size, log_scale], dim=-1)).to(shape.dtype)


def _gather_tokens(tokens: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return torch.gather(tokens, 1, index.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


class PhysioJEPA(nn.Module):
    def __init__(self, cfg: BaseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        model_cfg, data_cfg = cfg.model, cfg.data

        self.d_model = model_cfg.encoder_dim
        self.num_patches = data_cfg.num_patches
        self.isolate_targets = model_cfg.isolate_targets

        # --- context branch (student) ---------------------------------------
        self.patch_embed = KorsAmplitudePatchEmbed(data_cfg.patch_size, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.d_model))
        encoder_args = (self.d_model, model_cfg.encoder_heads, model_cfg.encoder_depth, model_cfg.mlp_ratio, model_cfg.dropout)
        self.context_encoder = LocalGlobalEncoder(*encoder_args, window=model_cfg.local_window)
        self.enc_norm = nn.LayerNorm(self.d_model)

        # --- target branch (EMA teacher, no gradients) -----------------------
        self.target_patch_embed = copy.deepcopy(self.patch_embed)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_norm = copy.deepcopy(self.enc_norm)
        self.register_buffer("target_pos_embed", self.pos_embed.detach().clone())
        for module in (self.target_patch_embed, self.target_encoder, self.target_norm):
            module.requires_grad_(False)

        self._student_params: List[nn.Parameter] = []
        self._target_params: List[nn.Parameter] = []
        for student, teacher in (
            (self.patch_embed, self.target_patch_embed),
            (self.context_encoder, self.target_encoder),
            (self.enc_norm, self.target_norm),
        ):
            self._student_params += list(student.parameters())
            self._target_params += list(teacher.parameters())

        # --- latent predictor ------------------------------------------------
        pred_dim = model_cfg.predictor_dim
        self.enc_to_pred = nn.Linear(self.d_model, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pred_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, pred_dim))
        self.predictor = transformer_encoder(
            pred_dim, model_cfg.predictor_heads, model_cfg.predictor_depth,
            model_cfg.mlp_ratio, model_cfg.dropout,
        )
        self.pred_norm = nn.LayerNorm(pred_dim)
        self.pred_to_target = nn.Linear(pred_dim, self.d_model)
        # Statement head (optional): the mean of the student's visible tokens -> the cart's report statements.
        use_statements = getattr(model_cfg, "w_statements", 0.0) > 0 and getattr(model_cfg, "num_statements", 0) > 0
        self.statement_head = nn.Linear(self.d_model, model_cfg.num_statements) if use_statements else None

        # Random multi-block masking (model/masking.py).
        self.patch_size = data_cfg.patch_size
        if cfg.masking.mask_ratio <= 0:
            raise ValueError("the signal JEPA needs masking.mask_ratio > 0 (0 is for the image student only).")
        self.masker = BlockMasker(self.num_patches, cfg.masking.mask_ratio, block_width=cfg.masking.block_width)
        self._attn_mask_cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
        self._init_weights()

    # ----------------------------------------------------------------- init
    def _init_weights(self) -> None:
        for tensor in (self.pos_embed, self.pred_pos_embed, self.mask_token):
            nn.init.trunc_normal_(tensor, std=0.02)
        self.target_pos_embed.copy_(self.pos_embed.detach())

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------ EMA
    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        target = [p.data for p in self._target_params]
        student = [p.data for p in self._student_params]
        torch._foreach_mul_(target, momentum)
        torch._foreach_add_(target, student, alpha=1.0 - momentum)
        self.target_pos_embed.mul_(momentum).add_(self.pos_embed.data, alpha=1.0 - momentum)

    # -------------------------------------------------------------- masking
    def _predictor_attn_mask(
        self, num_context: int, num_target: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Prevent target queries from attending to each other.

        I-JEPA gets this for free by running a separate predictor pass per
        target block. Doing it with one pass and an attention mask is cheaper
        and has the same effect: a masked query cannot copy its neighbours'
        predictions instead of inferring its own from the context.
        """
        if not self.isolate_targets:
            return None
        key = (num_context, num_target, device)
        cached = self._attn_mask_cache.get(key)
        if cached is None:
            total = num_context + num_target
            cached = torch.zeros(total, total, dtype=torch.bool, device=device)
            cached[num_context:, num_context:] = ~torch.eye(
                num_target, dtype=torch.bool, device=device
            )
            self._attn_mask_cache[key] = cached
        return cached

    # -------------------------------------------------------------- forward
    def _encode(self, encoder: nn.Module, tokens: torch.Tensor, positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        return encoder(tokens, positions)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        """Teacher latents over the full, unmasked sequence, unit length. Stop-gradient by construction."""
        tokens = self.target_patch_embed(x) + self.target_pos_embed
        return F.normalize(self.target_norm(self._encode(self.target_encoder, tokens)), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        context: Optional[torch.Tensor] = None,
    ) -> JEPAOutput:
        """``context``: the student's own copy of ``x`` (e.g. with artifacts); the teacher always encodes ``x``."""
        batch_size = x.size(0)
        student_x = x if context is None else context
        all_target_latents = self.encode_target(x)
        context_idx, target_idx = self.masker(batch_size, x.device, generator)

        # Student sees the context tokens only (local layers: neighbours by position in the record).
        tokens = _gather_tokens(self.patch_embed(student_x) + self.pos_embed, context_idx)
        h_context = self.enc_norm(self._encode(self.context_encoder, tokens, context_idx))

        context_input = self.enc_to_pred(h_context) + _gather_tokens(
            self.pred_pos_embed.expand(batch_size, -1, -1), context_idx
        )
        # Mask tokens carry the *target* positions: this is what makes the
        # predictor predict a specific masked location rather than an average.
        queries = self.mask_token.expand(batch_size, target_idx.size(1), -1) + _gather_tokens(
            self.pred_pos_embed.expand(batch_size, -1, -1), target_idx
        )

        sequence = torch.cat([context_input, queries], dim=1)
        attn_mask = self._predictor_attn_mask(
            context_input.size(1), queries.size(1), x.device
        )
        predicted = self.pred_norm(self.predictor(sequence, mask=attn_mask))

        pred_latents = F.normalize(self.pred_to_target(predicted[:, context_input.size(1):]), dim=-1)
        target_latents = _gather_tokens(all_target_latents, target_idx)
        statement_pred = self.statement_head(h_context.mean(dim=1)) if self.statement_head is not None else None
        return JEPAOutput(pred_latents, target_latents, target_idx, statement_pred)

    # ----------------------------------------------------------- evaluation
    def extract_features(self, x: torch.Tensor, use_teacher: bool = True) -> torch.Tensor:
        """Dense token features over the *full* sequence.

        Defaults to the teacher: it is the only branch that ever sees complete,
        unmasked sequences during pretraining, so probing it avoids the
        train/eval sequence-length mismatch the student suffers from.

        Deliberately *not* wrapped in ``no_grad``: gradient attribution back to
        the input signal needs to differentiate through here. Callers that only
        want features are responsible for their own ``torch.no_grad()``.
        """
        if use_teacher:
            tokens = self.target_patch_embed(x) + self.target_pos_embed
            return self.target_norm(self._encode(self.target_encoder, tokens))
        tokens = self.patch_embed(x) + self.pos_embed
        return self.enc_norm(self._encode(self.context_encoder, tokens))
