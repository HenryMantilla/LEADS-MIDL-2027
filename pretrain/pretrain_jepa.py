"""PhysioJEPA pretraining.

* **The LR schedule advances per optimizer step, not per epoch.** Previously
  ``SequentialLR`` was stepped once per epoch with ``warmup_epochs=5``, so the
  learning rate crept up over the first ~1.4k steps and the cosine decay
  afterwards had only ``epochs`` points of resolution. With PTB-XL at batch 64
  that meant peak LR landed exactly where the reported jepa_loss bottomed out
  and began regressing.
* Mixed precision (bf16 when available), grad clipping on unscaled gradients.
* No weight decay on norms, biases, positional embeddings or the mask token.
* Validation uses a fixed mask seed, so val loss is comparable across epochs.
* Checkpoints carry the optimizer/scheduler/step so runs are resumable.
* The EMA momentum for the target encoder follows a cosine ramp from
  ``base_momentum`` to ``final_momentum`` -- a fast-moving teacher early on,
  a near-frozen one late, as in I-JEPA/BYOL.

**Logged to wandb** (see ``pretrain/monitoring.py`` for why each exists):

* every ``log_interval`` steps -- ``step/total`` (loss), ``step/target_cosine``,
  ``step/target_std`` (collapse watchdog),
  ``step/grad_norm``, ``step/lr``, ``step/ema_momentum``,
  ``perf/samples_per_s``, ``perf/data_wait_frac``;
* every epoch -- ``train/loss``, ``val/total``, ``val/target_cosine``,
  ``val/target_std``, ``val/target_erank`` (effective rank of pooled teacher features),
  ``perf/epoch_minutes``, ``perf/gpu_peak_gib``;
* every ``--probe-every`` epochs -- ``probe/ptbxl_{super,sub,form,rhythm}_auroc``
  and their mean ``probe/ptbxl_mean_auroc`` (linear probes, PTB-XL val fold 9);

**Checkpoint selection is by mean probe AUROC over the PTB-XL tasks, not val
loss.** A second run showed why one task is not enough:
superclass and form peaked at epoch 3 while rhythm kept improving to epoch 15.
On MIMIC with anatomical masking the val loss was flat from epoch 5 onward
(0.165-0.186, cosine ~0.91 throughout: the target is the moving EMA teacher,
and its latents share a large common component), so a best-by-loss epoch is
noise among equals, while the probe peaked at epoch 5 (88.7) and drifted to
87.8 by epoch 40. ``best_*.pt`` holds the selected epoch and ``last_*.pt``
the latest one. Selection uses PTB-XL *val* fold 9, never the test fold --
state that in the paper when reporting PTB-XL results.
* config -- the full experiment config plus ``data/*`` and ``git/*`` metadata; summary -- ``best/val_loss``, ``best/epoch``,
  ``best/probe_auroc``, ``best/checkpoint``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import get_config
from constants import LEAD_ORDER
from datasets import get_dataloaders, to_device
from losses import JEPALoss, metrics_to_floats
from model.ecg_noise import ECGArtifacts
from model.jepa import PhysioJEPA
from pretrain.monitoring import OnlineProbe, effective_rank, run_metadata

VAL_MASK_SEED = 1234
NO_DECAY_KEYS = ("pos_embed", "mask_token", "bias")


# ------------------------------------------------------------------ schedules
def cosine_momentum(step: int, total_steps: int, base: float, final: float) -> float:
    progress = min(step / max(total_steps, 1), 1.0)
    return final - (final - base) * (math.cos(math.pi * progress) + 1.0) / 2.0


def build_scheduler(optimizer, total_steps: int, warmup_steps: int, min_ratio: float) -> LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)


def build_optimizer(model: PhysioJEPA, lr: float, weight_decay: float, fused: bool = False) -> AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(key in name for key in NO_DECAY_KEYS):
            no_decay.append(param)
        else:
            decay.append(param)
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=fused,  # single CUDA kernel for the whole update
    )


# ---------------------------------------------------------------------- loops
def _step_losses(model, criterion, signals, generator=None, context=None, statements=None):
    """JEPA loss + the optional statement target (``statements``: the label slot of ``datasets/mimic.py``)."""
    output = model(signals, generator=generator, context=context)
    loss, metrics = criterion(output.pred_latents, output.target_latents)
    w_jepa = getattr(model.cfg.model, "w_jepa", 1.0)   # 0: statements only (configs before 2026-11-26 have no field)
    if w_jepa != 1.0:
        metrics["loss/latent"] = loss.detach()          # still logged, so the run shows what JEPA would have scored
        loss = w_jepa * loss
    if statements is not None and output.statement_pred is not None:   # machine statements (model.w_statements > 0)
        metrics["loss/latent"] = metrics.get("loss/latent", loss.detach())
        seen = torch.isfinite(statements)                   # NaN = the ECG has no report row
        truth = torch.where(seen, statements, torch.zeros_like(statements))
        per_value = F.binary_cross_entropy_with_logits(output.statement_pred.float(), truth, reduction="none") * seen
        statement_loss = per_value.sum() / seen.sum().clamp(min=1)
        metrics["loss/statements"] = statement_loss.detach()
        loss = loss + model.cfg.model.w_statements * statement_loss
        metrics["loss/total"] = loss.detach()
    return loss, metrics, output


def _statements(batch, device):
    """The statement targets travel in the label slot (``datasets/mimic.py``); empty when the target is off."""
    return batch[1].to(device, non_blocking=True).float() if batch[1].numel() else None


def train_one_epoch(
    model, loader, optimizer, scheduler, criterion, device, state, cfg, logger
) -> float:
    model.train()
    running = torch.zeros((), device=device)
    autocast = torch.autocast(
        device_type=device.type, dtype=state["amp_dtype"], enabled=state["amp"]
    )
    scaler: Optional[torch.amp.GradScaler] = state["scaler"]
    progress = tqdm(total=len(loader), desc=f"epoch {state['epoch']:03d}", leave=False)
    iterator = iter(loader)
    # Throughput, windowed between log points (which already sync with the GPU).
    window_start, window_wait, window_samples = time.perf_counter(), 0.0, 0

    for _ in range(len(loader)):
        fetch = time.perf_counter()
        batch = next(iterator)
        window_wait += time.perf_counter() - fetch
        window_samples += batch[0].size(0)
        signals = to_device(batch[0], device, cfg.data.normalize)
        context = state["artifacts"](signals) if state.get("artifacts") is not None else None   # student only
        optimizer.zero_grad(set_to_none=True)
        with autocast:
            loss, metrics, _ = _step_losses(model, criterion, signals, context=context, statements=_statements(batch, device))

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.trainable_parameters(), cfg.training.max_grad_norm
        )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()

        momentum = cosine_momentum(
            state["step"],
            state["total_steps"],
            cfg.training.base_momentum,
            cfg.training.final_momentum,
        )
        model.update_target_encoder(momentum)

        running += metrics["loss/total"].detach()
        state["step"] += 1
        progress.update(1)
        # Host sync only here, once per log interval.
        if state["step"] % cfg.experiment.log_interval == 0:
            values = metrics_to_floats({**metrics, "grad_norm": grad_norm})
            elapsed = time.perf_counter() - window_start
            perf = {"perf/samples_per_s": window_samples / elapsed, "perf/data_wait_frac": window_wait / elapsed}
            window_start, window_wait, window_samples = time.perf_counter(), 0.0, 0
            if logger is not None:
                logger.log(
                    {
                        **{f"step/{k.split('/', 1)[-1]}": v for k, v in values.items()},
                        "step/lr": scheduler.get_last_lr()[0],
                        "step/ema_momentum": momentum,
                        **perf,
                    },
                    step=state["step"],
                )
            progress.set_postfix(
                total=f"{values['loss/total']:.3f}",
                cos=f"{values['diag/target_cosine']:.3f}",
                std=f"{values['diag/target_std']:.4f}",
                sps=f"{perf['perf/samples_per_s']:.0f}",
            )
    progress.close()
    return running.item() / max(len(loader), 1)


ERANK_SAMPLES = 8192  # pooled teacher features used for the effective rank


@torch.no_grad()
def validate(model, loader, criterion, device, state, cfg) -> Dict[str, float]:
    """Masked losses (fixed mask seed), effective rank of the teacher."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(VAL_MASK_SEED)
    totals: Dict[str, torch.Tensor] = {}
    pooled, kept = [], 0
    autocast = torch.autocast(
        device_type=device.type, dtype=state["amp_dtype"], enabled=state["amp"]
    )
    for batch in loader:
        signals = to_device(batch[0], device, cfg.data.normalize)
        with autocast:
            _, metrics, _ = _step_losses(model, criterion, signals, generator=generator, statements=_statements(batch, device))
            if kept < ERANK_SAMPLES:
                pooled.append(model.extract_features(signals, use_teacher=True).mean(dim=1).float())
                kept += signals.size(0)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value.float()
    out = {key: value / max(len(loader), 1) for key, value in metrics_to_floats(totals).items()}
    out["diag/target_erank"] = effective_rank(torch.cat(pooled)[:ERANK_SAMPLES])
    return out


# ----------------------------------------------------------------------- main
def _val_key(key: str) -> str:
    return f"val/{key.split('/', 1)[1]}" if key.startswith(("loss/", "diag/")) else f"val/{key}"


def run(cfg, probe_every: int = 1, probe_epochs: int = 50, tag: Optional[str] = None, stop_after: Optional[int] = None) -> None:
    torch.manual_seed(cfg.experiment.seed)
    torch.backends.cudnn.benchmark = True  # input shape is fixed, so autotuning pays off
    os.makedirs(cfg.experiment.checkpoint_dir, exist_ok=True)
    device = torch.device(
        cfg.experiment.device if torch.cuda.is_available() else "cpu"
    )

    logger = None
    if cfg.experiment.use_wandb:
        import wandb

        wandb.init(
            project=cfg.experiment.project_name,
            name=cfg.experiment.run_name,
            config=cfg.to_dict(),
        )
        logger = wandb

    # Labels ride along in the batch but are never read: pretraining is label-free.
    # Normalisation runs on the GPU (``to_device``), which frees the loader workers.
    train_loader, val_loader, _, _ = get_dataloaders(cfg, normalize_on_device=True)
    model = PhysioJEPA(cfg).to(device)
    if probe_every < 1:
        raise ValueError("--probe-every must be >= 1: the checkpoint is selected by the online PTB-XL probe.")
    probe = OnlineProbe(cfg.data.normalize, epochs=probe_epochs, num_workers=cfg.data.num_workers)
    if logger is not None:
        logger.config.update({**run_metadata(cfg, train_loader, val_loader),
                              "monitor/probe_every": probe_every, "monitor/probe_epochs": probe_epochs}, allow_val_change=True)
    criterion = JEPALoss().to(device)

    optimizer = build_optimizer(model, cfg.training.lr, cfg.training.weight_decay, fused=device.type == "cuda")
    total_steps = len(train_loader) * cfg.training.epochs
    scheduler = build_scheduler(
        optimizer,
        total_steps,
        warmup_steps=int(total_steps * cfg.training.warmup_ratio),
        min_ratio=cfg.training.min_lr_ratio,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_enabled = cfg.experiment.amp and device.type == "cuda"
    state = {
        "step": 0,
        "epoch": 0,
        "total_steps": total_steps,
        "amp": amp_enabled,
        "amp_dtype": torch.bfloat16 if use_bf16 else torch.float16,
        "scaler": torch.amp.GradScaler("cuda")
        if amp_enabled and not use_bf16
        else None,
        "artifacts": ECGArtifacts(cfg.training.artifact_p, (cfg.training.artifact_snr_min, cfg.training.artifact_snr_max),
                                  cfg.data.sampling_rate) if cfg.training.artifact_p > 0 else None,
    }

    trainable = sum(p.numel() for p in model.trainable_parameters())
    print(
        f"\n{cfg.data.dataset.upper()} | mask_ratio={cfg.masking.mask_ratio} | "
        f"{trainable / 1e6:.1f}M trainable params | {total_steps} steps | "
        f"amp={'bf16' if use_bf16 and amp_enabled else 'fp16' if amp_enabled else 'off'}"
    )

    # Names keep the masking: "_block" = random multi-block, every teacher since 2026-11-18; "_anatomical" =
    # the removed anatomical masking (older teachers; the 2026-10-26 block run had no suffix).
    suffix = "_block"
    suffix += f"_{tag}" if tag else ""  # --tag keeps sweep runs from overwriting each other
    save_path = os.path.join(
        cfg.experiment.checkpoint_dir, f"best_{cfg.data.dataset}_jepa{suffix}.pt"
    )
    last_path = os.path.join(cfg.experiment.checkpoint_dir, f"last_{cfg.data.dataset}_jepa{suffix}.pt")
    best_score, probe_auroc = float("-inf"), None
    if logger is not None:
        logger.summary["best/selected_by"] = "probe"

    for epoch in range(1, min(stop_after or cfg.training.epochs, cfg.training.epochs) + 1):   # stop_after: smoke tests, schedule unchanged
        state["epoch"] = epoch
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, state, cfg, logger
        )
        val_metrics = validate(model, val_loader, criterion, device, state, cfg)
        if probe is not None and (epoch % probe_every == 0 or epoch in (cfg.training.epochs, stop_after)):
            probe_scores = probe(model, device)
            probe_auroc = probe_scores["probe/ptbxl_mean_auroc"]
            val_metrics.update(probe_scores)
        perf = {"perf/epoch_minutes": (time.perf_counter() - epoch_start) / 60}
        if device.type == "cuda":
            perf["perf/gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30

        if logger is not None:
            logger.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    **{(k if k.startswith("probe/") else _val_key(k)): v for k, v in val_metrics.items()},
                    **perf,
                },
                step=state["step"],
            )
        print(
            f"epoch {epoch:03d}/{cfg.training.epochs} | train {train_loss:.4f} | "
            f"val {val_metrics['loss/total']:.4f} | "
            f"cos {val_metrics['diag/target_cosine']:.3f} | "
            f"target_std {val_metrics['diag/target_std']:.4f} | erank {val_metrics['diag/target_erank']:.1f}"
            + (" | probe " + " ".join(f"{k.split('_')[1]} {v:.2f}" for k, v in val_metrics.items()
                                      if k.startswith("probe/ptbxl_")) if probe_auroc is not None and "probe/ptbxl_mean_auroc" in val_metrics else "")
            + f" | {perf['perf/epoch_minutes']:.1f} min"
        )

        payload = {
            "epoch": epoch,
            "step": state["step"],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_metrics": val_metrics,
            "config": cfg.to_dict(),
            "selected_by": "probe",
            # Marks checkpoints trained after the lead-order/Kors fixes.
            "lead_order": list(LEAD_ORDER),
        }
        torch.save(payload, last_path)

        score = val_metrics.get("probe/ptbxl_mean_auroc")  # None on epochs without a probe
        if score is not None and score > best_score:
            best_score = score
            torch.save(payload, save_path)
            print(f"  -> saved {save_path} (mean probe AUROC {score:.2f})")
            if logger is not None:
                logger.summary.update({"best/val_loss": val_metrics["loss/total"], "best/epoch": epoch, "best/checkpoint": save_path})
                logger.summary.update({f"best/{k.split('/')[1]}": v for k, v in val_metrics.items() if k.startswith("probe/")})

    if logger is not None:
        if probe_auroc is not None:
            logger.summary["final/ptbxl_mean_auroc"] = probe_auroc
        logger.finish()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PhysioJEPA pretraining (label-free: no --task, one encoder serves every task)"
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--mask-ratio", type=float, default=None)
    parser.add_argument("--dataset", default="mimic", choices=["mimic"],
                        help="the waveform source of pretraining (label-free): MIMIC-IV-ECG")
    parser.add_argument("--probe-every", type=int, default=1, metavar="N",
                        help="linear-probe PTB-XL superclasses every N epochs and at the end (0 = off)")
    parser.add_argument("--tag", default=None,
                        help="suffix for the run name and checkpoint files (keeps sweep runs apart)")
    parser.add_argument("--probe-epochs", type=int, default=50, help="epochs for that monitoring probe")
    parser.add_argument("--patch-embed", default=None, choices=["kors_amp"],
                        help="kors_amp (the default): 12 leads -> 3D VCG (Kors) before patching, plus each token's size in mV")
    parser.add_argument("--attention", default=None, choices=["local_global"],
                        help="encoder attention: local_global (the default; VGGT-style: local layers alternate with global ones)")
    parser.add_argument("--artifact-p", type=float, default=None,
                        help="share of training ECGs whose student input gets synthetic artifacts (wander, motion, EMG, power "
                        "line); the teacher sees the clean ECG (default 0 = off)")
    parser.add_argument("--artifact-snr", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="SNR range in dB for --artifact-p (default 0 24)")
    parser.add_argument("--seed", type=int, default=None, help="training seed (default: config, 42); the data split does not change")
    parser.add_argument("--w-statements", type=float, default=None,
                        help="weight of the machine-statement target: which of the cart's 187 report statements the ECG "
                        "has (datasets/statements.py; python -m datasets.statements). Main teacher: 1.0. 0 = off")
    parser.add_argument("--w-jepa", type=float, default=None,
                        help="weight of the JEPA latent-prediction loss (default 1.0). 0 with --w-statements 1.0 = the "
                        "statements-only ablation (2026-11-26)")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="stop after this many epochs, keeping the --epochs schedule (smoke tests)")
    parser.add_argument("--local-window", type=int, default=None,
                        help="local_global: patches a local layer reaches on each side (default 5 = +-500 ms)")
    parser.add_argument("--num-workers", type=int, default=None, help="data-loader workers (default: config, 8)")
    parser.add_argument("--predictor-depth", type=int, default=None,
                        help="predictor layers (default: the config's 4). The predictor is dropped after pretraining, so "
                        "a deeper one leaves the encoder's size (5.7M) unchanged (arm pred8, 2026-11-22)")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    overrides = {
        "model.patch_embed": args.patch_embed,
        "model.attention": args.attention,
        "model.local_window": args.local_window,
        "model.w_statements": args.w_statements,
        "model.w_jepa": args.w_jepa,
        "experiment.seed": args.seed,
        "training.artifact_p": args.artifact_p,
        "training.artifact_snr_min": args.artifact_snr[0] if args.artifact_snr else None,
        "training.artifact_snr_max": args.artifact_snr[1] if args.artifact_snr else None,
        "data.batch_size": args.batch_size,
        "data.num_workers": args.num_workers,
        "training.epochs": args.epochs,
        "training.lr": args.lr,
        "masking.mask_ratio": args.mask_ratio,
        "model.predictor_depth": args.predictor_depth,
    }
    if args.no_wandb:
        overrides["experiment.use_wandb"] = False
    if args.no_amp:
        overrides["experiment.amp"] = False

    if args.w_statements:
        from datasets.statements import STATEMENTS_META
        with open(os.path.join("cache", args.dataset, STATEMENTS_META), "r", encoding="utf-8") as handle:
            overrides["model.num_statements"] = len(json.load(handle)["vocabulary"])
    cfg = get_config(dataset=args.dataset, **overrides)
    cfg.experiment.run_name = f"jepa-{cfg.data.dataset}-block"
    if args.tag:
        cfg.experiment.run_name += f"-{args.tag}"
    run(cfg, probe_every=args.probe_every, probe_epochs=args.probe_epochs, tag=args.tag, stop_after=args.max_epochs)


if __name__ == "__main__":
    main()