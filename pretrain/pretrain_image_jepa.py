"""ImageJEPA pretraining: ECG-Image-Kit pages of MIMIC-IV-ECG records, taught by a frozen MIMIC signal JEPA.

Prerequisites, in order:
  python -m datasets.prepare_mimic                                      # signal cache (+ the 187 statements)
  python pretrain/pretrain_jepa.py --dataset mimic ...                  # the signal teacher (see scripts/)
  third_party/kit-venv/bin/python benchmarks/kit_images.py training   # the training pages -> cache/kit_rgb

See ``model/image_jepa.py`` for the objective. Optimiser, LR schedule, AMP and
checkpointing follow ``pretrain_jepa.py``; there is no EMA step because the
teacher is frozen. The checkpoint is the epoch with the lowest validation ``loss/total``.

**Validation also measures recovery** against the frozen teacher, on the val pages:

* ``recovery/cos``: cosine between the predicted teacher latents and the true ones at all 100 signal positions.
  ``recovery/prior`` is the same score for a trivial predictor (the val-batch mean latent at that position):
  teacher latents share a large common component, so raw cosine flatters.
* ``recovery/ccos``: the same cosine after removing each position's batch-mean latent from both sides, so it only
  credits record-specific content; its trivial baseline is 0.
* ``recovery/spec_slow|cardiac|fast``: phase-aware spectral coherence of the centred recovered vs teacher latent
  sequences, per band (< 0.6 Hz, 0.6-3 Hz = 36-180 bpm, > 3 Hz): 1 = same amplitude and timing, 0 = unrelated.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import get_config
from constants import LEAD_ORDER
from datasets import to_device
from datasets.meeti import get_dataloaders
from losses import ImageJEPALoss, metrics_to_floats
from model.augment import ColourJitter
from model.image_jepa import ImageJEPA, load_signal_teacher
from pretrain.pretrain_jepa import NO_DECAY_KEYS, build_scheduler

def _batch(batch, device, normalize):
    signals, images = batch
    return to_device(signals, device, normalize), images.to(device, non_blocking=True)


def _step(model, criterion, batch, device, normalize, augment=None):
    signals, images = _batch(batch, device, normalize)
    if augment is not None:   # training only: colour / contrast varied, the targets stay those of the signal
        images = augment(images)
    return criterion(model(images, signals))


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, state, cfg, logger) -> float:
    """One epoch. Also measures throughput: ``perf/img_per_s`` and
    ``perf/data_wait_frac`` -- the share of wall time the training loop sat
    blocked on the DataLoader. High wait = input-bound (more workers); near 0
    = GPU-bound (the model is the cost). Timings are windowed between log
    points, which already synchronise with the GPU, so they are exact
    without adding syncs of their own."""
    model.train()
    running = torch.zeros((), device=device)
    autocast = torch.autocast(device_type=device.type, dtype=state["amp_dtype"], enabled=state["amp"])
    scaler = state["scaler"]
    progress = tqdm(total=len(loader), desc=f"epoch {state['epoch']:03d}", leave=False)
    iterator = iter(loader)
    window_start, window_wait, window_images = time.perf_counter(), 0.0, 0
    for _ in range(len(loader)):
        fetch = time.perf_counter()
        batch = next(iterator)
        waited = time.perf_counter() - fetch
        window_wait += waited
        window_images += batch[1].size(0)
        optimizer.zero_grad(set_to_none=True)
        with autocast:
            loss, metrics = _step(model, criterion, batch, device, state["normalize"], augment=state.get("augment"))
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), cfg.training.max_grad_norm)
        if not math.isfinite(float(grad_norm)):   # a NaN / inf gradient never reaches the weights (one host sync per step)
            state["skipped"] += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.update()
        else:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        scheduler.step()

        running += metrics["loss/total"]
        state["step"] += 1
        progress.update(1)
        if state["step"] % cfg.experiment.log_interval == 0:
            values = metrics_to_floats({**metrics, "grad_norm": grad_norm})
            values["skipped_steps"] = float(state["skipped"])  # synchronises with the GPU
            elapsed = time.perf_counter() - window_start
            values["perf/img_per_s"], values["perf/data_wait_frac"] = window_images / elapsed, window_wait / elapsed
            window_start, window_wait, window_images = time.perf_counter(), 0.0, 0
            if logger is not None:
                logger.log(
                    {**{f"step/{k.split('/', 1)[-1]}": v for k, v in values.items()}, "step/lr": scheduler.get_last_lr()[0]},
                    step=state["step"],
                )
            progress.set_postfix(
                total=f"{values['loss/total']:.3f}", cos=f"{values['diag/target_cosine']:.3f}",
                top1=f"{values['diag/align_top1']:.2f}", img_s=f"{values['perf/img_per_s']:.0f}",
                wait=f"{values['perf/data_wait_frac']:.0%}",
            )
    progress.close()
    return running.item() / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, criterion, device, state) -> Dict[str, float]:
    """Losses plus how much of the teacher's latent sequence the full page recovers."""
    model.eval()
    autocast = torch.autocast(device_type=device.type, dtype=state["amp_dtype"], enabled=state["amp"])
    totals: Dict[str, torch.Tensor] = {}
    cos_sum = ccos_sum = torch.zeros((), device=device)
    count = 0
    prior_sum = torch.zeros((), device=device)
    spec_cross = spec_pred = spec_true = None
    for batch in loader:
        with autocast:
            _, metrics = _step(model, criterion, batch, device, state["normalize"])
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value.float()

        signals, images = _batch(batch, device, state["normalize"])
        with autocast:
            recovery = model.recover(images)
            teacher = model.teacher.encode_target(signals)
        predicted, true = recovery.latents.float(), teacher.float()
        cosine = (predicted * true).sum(dim=-1)  # [B, 100]
        prior = F.normalize(true.mean(dim=0, keepdim=True), dim=-1)
        prior_sum += (prior * true).sum(dim=-1).mean()
        predicted_c, true_c = predicted - predicted.mean(0, keepdim=True), true - true.mean(0, keepdim=True)
        centered = F.cosine_similarity(predicted_c, true_c, dim=-1)
        pf, tf = torch.fft.rfft(predicted_c, dim=1), torch.fft.rfft(true_c, dim=1)  # [B, F, D]
        cross, p_pow, t_pow = (pf * tf.conj()).real.sum((0, 2)), pf.abs().square().sum((0, 2)), tf.abs().square().sum((0, 2))
        spec_cross, spec_pred, spec_true = (cross, p_pow, t_pow) if spec_cross is None else (
            spec_cross + cross, spec_pred + p_pow, spec_true + t_pow)
        cos_sum, ccos_sum, count = cos_sum + cosine.sum(), ccos_sum + centered.sum(), count + cosine.numel()

    out = {key: value / max(len(loader), 1) for key, value in metrics_to_floats(totals).items()}
    out["recovery/cos"] = float(cos_sum / max(count, 1))
    out["recovery/prior"] = float(prior_sum / max(len(loader), 1))
    out["recovery/ccos"] = float(ccos_sum / max(count, 1))
    if spec_cross is not None:
        cfg_data = model.teacher.cfg.data
        freqs = torch.fft.rfftfreq(model.num_signal_patches, d=cfg_data.patch_size / cfg_data.sampling_rate).to(device)
        for band, keep in (("slow", freqs < 0.6), ("cardiac", (freqs >= 0.6) & (freqs <= 3.0)), ("fast", freqs > 3.0)):
            if keep.any():
                out[f"recovery/spec_{band}"] = float(spec_cross[keep].sum() / (spec_pred[keep].sum() * spec_true[keep].sum()).sqrt().clamp(min=1e-8))
    return out

# What each epoch sends to wandb as val/<key>; every validation number goes to <checkpoint_dir>/<run>_val.jsonl.
VAL_CORE = {
    "loss/total": "loss/total", "loss/latent": "loss/latent", "loss/align": "loss/align",
    "recovery/ccos": "recovery/ccos", "recovery/spec_cardiac": "recovery/cardiac_coherence",
}


def log_validation(logger, val: Dict[str, float], epoch: int, step: int, train_loss: float, path: str) -> None:
    """Core metrics to wandb, everything to a JSONL file."""
    import json

    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"epoch": epoch, "step": step, **val}) + "\n")
    if logger is not None:
        logger.log({"epoch": epoch, "train/loss": train_loss,
                    **{f"val/{name}": val[key] for key, name in VAL_CORE.items() if key in val}}, step=step)


def build_optimizer(model, lr: float, weight_decay: float, encoder_lr_scale: float, fused: bool = False):
    """AdamW with the pretrained ViT (LoRA + patch embedding) at ``lr * encoder_lr_scale``
    and everything trained from scratch at ``lr``; no decay on norms/biases/embeddings."""
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        encoder = name.startswith("encoder.")
        no_decay = param.ndim <= 1 or any(key in name for key in NO_DECAY_KEYS)
        key = (encoder, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr * (encoder_lr_scale if encoder else 1.0),
                           "weight_decay": 0.0 if no_decay else weight_decay}
        groups[key]["params"].append(param)
    return torch.optim.AdamW(list(groups.values()), lr=lr, betas=(0.9, 0.95), fused=fused)


def run(cfg, compile_model: bool = False) -> None:
    torch.manual_seed(cfg.experiment.seed)
    torch.backends.cudnn.benchmark = True
    # TF32 for whatever still runs in float32 outside autocast (norms, the
    # optimizer): same model, faster matmuls.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(cfg.experiment.checkpoint_dir, exist_ok=True)
    device = torch.device(cfg.experiment.device if torch.cuda.is_available() else "cpu")

    logger = None
    if cfg.experiment.use_wandb:
        import wandb

        wandb.init(project=cfg.experiment.project_name, name=cfg.experiment.run_name, config=cfg.to_dict(),
                   group=cfg.experiment.group or None)
        logger = wandb

    teacher = load_signal_teacher(cfg.image.signal_checkpoint, device)
    train_loader, val_loader = get_dataloaders(cfg)
    model = ImageJEPA(cfg, teacher).to(device)
    criterion = ImageJEPALoss(cfg.image.w_align).to(device)
    if compile_model:
        # In-place Module.compile keeps state_dict keys unchanged, so
        # checkpoints stay loadable without torch.compile. Shapes are static
        # (whole pages), so it compiles once per batch size.
        # The teacher is called via encode_target, so compile its encoder stack.
        for module in (model.encoder, model.predictor, model.teacher.target_encoder):
            module.compile()

    optimizer = build_optimizer(model, cfg.training.lr, cfg.training.weight_decay, cfg.image.encoder_lr_scale,
                                fused=device.type == "cuda")
    total_steps = len(train_loader) * cfg.training.epochs
    scheduler = build_scheduler(
        optimizer, total_steps, warmup_steps=int(total_steps * cfg.training.warmup_ratio), min_ratio=cfg.training.min_lr_ratio
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = cfg.experiment.amp and device.type == "cuda"
    state = {
        "step": 0, "epoch": 0, "amp": amp, "total_steps": total_steps, "skipped": 0,
        "amp_dtype": torch.bfloat16 if use_bf16 else torch.float16,
        "scaler": torch.amp.GradScaler("cuda") if amp and not use_bf16 else None,
        # Signals must be normalised exactly as the teacher saw them in pretraining.
        "normalize": teacher.cfg.data.normalize,
        "augment": ColourJitter(cfg.image.colour_jitter).to(device) if cfg.image.colour_jitter > 0 else None,
    }

    trainable = sum(p.numel() for p in model.trainable_parameters())
    print(
        f"\nImageJEPA | {cfg.image.encoder} {model.rows}x{model.cols} tokens | "
        + f"{trainable / 1e6:.1f}M trainable | {total_steps} steps"
    )

    best = float("inf")
    save_path = os.path.join(cfg.experiment.checkpoint_dir, f"best_{cfg.experiment.run_name}.pt")
    for epoch in range(1, cfg.training.epochs + 1):
        state["epoch"] = epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, state, cfg, logger)
        val = validate(model, val_loader, criterion, device, state)
        val["train/skipped_steps"] = float(state["skipped"])   # steps dropped for a non-finite gradient
        log_validation(logger, val, epoch, state["step"], train_loss,
                       os.path.join(cfg.experiment.checkpoint_dir, f"{cfg.experiment.run_name}_val.jsonl"))
        print(
            f"epoch {epoch:03d}/{cfg.training.epochs} | train {train_loss:.4f} | val {val['loss/total']:.4f} | "
            f"latent {val['loss/latent']:.4f} | "
            + f"non-finite steps {state['skipped']}/{state['step']}\n"
            f"  recovery centered cos {val['recovery/ccos']:.3f} (raw {val['recovery/cos']:.3f} vs prior {val['recovery/prior']:.3f})"
            + f" | spectral coherence cardiac {val.get('recovery/spec_cardiac', float('nan')):.3f}"
        )
        if val["loss/total"] < best:
            best = val["loss/total"]
            torch.save(
                {
                    "epoch": epoch, "step": state["step"], "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "val_metrics": val, "config": cfg.to_dict(), "lead_order": list(LEAD_ORDER),
                    "wandb_run": logger.run.path if logger is not None else None,  # the benchmark logs bench/* here
                },
                save_path,
            )
            print(f"  -> saved {save_path} (val {best:.5f})")
    if logger is not None:
        logger.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="ImageJEPA: ECG image encoder taught by a frozen signal JEPA")
    parser.add_argument("--signal-checkpoint", default=None, help="frozen PhysioJEPA teacher (MIMIC-pretrained)")
    parser.add_argument("--encoder", default=None, help="timm model name")
    parser.add_argument("--no-pretrained", action="store_true", help="random-init image encoder (offline smoke tests)")
    parser.add_argument("--lora-rank", type=int, default=None, help="0 = full fine-tune")
    parser.add_argument("--image-cache-dir", default=None, help="image cache (default cache/kit_rgb: the kit pages)")
    parser.add_argument("--w-align", type=float, default=None, help="global image<->signal InfoNCE weight")
    parser.add_argument("--colour-jitter", type=float, default=None, metavar="STRENGTH",
                        help="light colour / contrast variation of the colour kit pages between epochs (1 = default)")
    parser.add_argument("--tag", default=None, help="run name suffix; the checkpoint is checkpoints/meeti/best_image-jepa-<tag>.pt")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--wandb-group", default=None, help="wandb run group, e.g. an ablation study")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--predictor-depth", type=int, default=None,
                        help="cross-modal predictor layers (default: the config's 4; arm pred8ip8, 2026-11-23, as the "
                        "signal teacher's pred8)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--compile", action="store_true", help="torch.compile encoder, predictor and teacher (in place)")
    args = parser.parse_args()

    overrides = {
        "image.signal_checkpoint": args.signal_checkpoint,
        "image.encoder": args.encoder,
        "image.lora_rank": args.lora_rank,
        "image.w_align": args.w_align,
        "image.colour_jitter": args.colour_jitter,
        "data.image_cache_dir": args.image_cache_dir,
        "data.batch_size": args.batch_size,
        "data.num_workers": args.num_workers,
        "training.epochs": args.epochs,
        "training.lr": args.lr,
        "model.predictor_depth": args.predictor_depth,
        "experiment.device": args.device,
        "experiment.seed": args.seed,
        "experiment.group": args.wandb_group,
    }
    if args.no_pretrained:
        overrides["image.pretrained"] = False
    if args.no_wandb:
        overrides["experiment.use_wandb"] = False
    if args.no_amp:
        overrides["experiment.amp"] = False
    cfg = get_config("meeti", **overrides)
    cfg.experiment.run_name = f"image-jepa-{args.tag or 'untagged'}"
    run(cfg, compile_model=args.compile)


if __name__ == "__main__":
    main()
