
"""Pretraining objectives: JEPALoss (signal JEPA) and ImageJEPALoss (image student).

Both return ``(loss, metrics)`` with ``metrics`` as detached device tensors,
not Python floats: calling ``.item()`` per metric per step forces a
CPU<->GPU sync each time and stalls the training loop. Callers accumulate on
device and convert with ``metrics_to_floats`` only when they log.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def metrics_to_floats(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Move a dict of scalar tensors to the host in a single sync."""
    if not metrics:
        return {}
    values = torch.stack([value.detach().float() for value in metrics.values()]).tolist()
    return dict(zip(metrics.keys(), values))


class JEPALoss(nn.Module):
    """Latent prediction error between predicted and EMA-target latents.

    Both sides arrive L2-normalised from ``model/jepa.py``, so the squared
    error is exactly ``2 - 2*cos``: 0.0 = perfect, 2.0 = orthogonal, 4.0 =
    anti-aligned. That makes the logged number an interpretable alignment
    score rather than an arbitrary scale. It is BYOL's normalised MSE
    (Grill et al. 2020): an L2 loss on unit-length vectors, blind to their
    magnitude. I-JEPA instead uses smooth L1 and V-JEPA / ECG-JEPA L1, both
    on LayerNorm-ed targets with a raw prediction; at our budget L1 was 0.69
    and smooth L1 (with ECG-JEPA's schedules) 0.95 AUROC worse, so both were
    removed.

    ``diag/target_std`` is the collapse watchdog -- representational collapse
    is JEPA's characteristic failure mode, and it is invisible in the loss
    itself (a collapsed teacher is trivially predictable, so the loss looks
    *great* while the features become worthless). It is the per-dimension std
    of the unit-norm target latents: for D-dimensional latents spread over the
    sphere it sits near ``1/sqrt(D)`` (~0.063 at D=256); trending toward 0
    means collapse.
    """

    @staticmethod
    def _target_std(target: torch.Tensor) -> torch.Tensor:
        return target.reshape(-1, target.size(-1)).std(dim=0).mean()

    def forward(
        self,
        pred_latents: torch.Tensor,
        target_latents: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        cosine = (pred_latents * target_latents).sum(dim=-1)
        loss = (2.0 - 2.0 * cosine).mean()

        metrics = {
            "loss/total": loss.detach(),
            "diag/target_cosine": cosine.mean().detach(),
            "diag/target_std": self._target_std(target_latents).detach(),
        }
        return loss, metrics


class ImageJEPALoss(nn.Module):
    """ImageJEPA objective (see ``model/image_jepa.py``)::

        latent  +  w_align * InfoNCE

    * ``latent``: ``2 - 2*cos`` against the frozen signal teacher at every time
      step, exactly ``JEPALoss``.
    * ``align``: CLIP's symmetric cross-entropy between pooled image and
      signal embeddings over in-batch negatives.

    ``diag/align_top1`` is in-batch image->signal retrieval accuracy (chance ``1 / batch``).
    """

    def __init__(self, w_align: float = 0.1) -> None:
        super().__init__()
        self.latent = JEPALoss()
        self.w_align = w_align

    def forward(self, output) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        latent_loss, metrics = self.latent(output.pred_latents, output.target_latents)
        image = F.normalize(output.image_global.float(), dim=-1)
        signal = F.normalize(output.signal_global.float(), dim=-1)
        logits = output.logit_scale.float() * image @ signal.t()
        labels = torch.arange(len(logits), device=logits.device)
        align_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        loss = latent_loss + self.w_align * align_loss
        metrics.update({
            "loss/latent": latent_loss.detach(),
            "loss/align": align_loss.detach(),
            "diag/align_top1": (logits.argmax(dim=1) == labels).float().mean().detach(),
        })

        metrics["loss/total"] = loss.detach()
        return loss, metrics
