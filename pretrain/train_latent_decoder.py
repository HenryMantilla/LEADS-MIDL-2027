"""Train the evaluation-only latent -> waveform decoder for a frozen signal teacher.

See ``model/latent_decoder.py``. The teacher stays frozen; only the small
decoder learns, on MIMIC signals (a patient subset is plenty). The val score
printed at the end -- per-lead Pearson r and SNR of teacher-latents ->
waveform -- is the **ceiling** for ImageJEPA's voltage-level recovery.

    python pretrain/train_latent_decoder.py --signal-checkpoint checkpoints/mimic/best_mimic_jepa_anatomical_sweep_mask0.7_lr3e-4_ep10.pt
    python pretrain/pretrain_image_jepa.py ... --decoder auto   # = the teacher's own decoder
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from config import get_config
from datasets import get_dataloaders, to_device
from model.image_jepa import load_signal_teacher
from model.latent_decoder import LatentDecoder, decoder_path, waveform_scores
from pretrain.pretrain_jepa import build_scheduler


@torch.no_grad()
def evaluate(decoder, teacher, loader, device, normalize, amp) -> Dict[str, float]:
    decoder.eval()
    totals, batches = {"r": 0.0, "snr_db": 0.0, "mse": 0.0}, 0
    for batch in loader:
        signals = to_device(batch[0], device, normalize)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            pred = decoder(teacher.encode_target(signals))
        scores = waveform_scores(pred, signals)
        totals["r"] += float(scores["r"])
        totals["snr_db"] += float(scores["snr_db"])
        totals["mse"] += float(F.mse_loss(pred.float(), signals))
        batches += 1
    return {k: v / max(batches, 1) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation-only decoder: frozen teacher latents -> waveform")
    parser.add_argument("--signal-checkpoint", required=True, help="the frozen teacher this decoder reads (one decoder per teacher)")
    parser.add_argument("--out", default=None, help="default: the teacher's own decoder path (model/latent_decoder.py::decoder_path)")
    parser.add_argument("--subset", type=float, default=0.1, help="fraction of MIMIC patients (default 10%%)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    teacher = load_signal_teacher(args.signal_checkpoint, device)
    normalize = teacher.cfg.data.normalize
    cfg = get_config("mimic", **{"data.subset_frac": args.subset, "data.batch_size": args.batch_size,
                                 "data.num_workers": args.num_workers, "data.normalize": normalize})
    train_loader, val_loader, _, _ = get_dataloaders(cfg, normalize_on_device=True)

    decoder = LatentDecoder(teacher.d_model, teacher.num_patches, teacher.cfg.data.patch_size,
                            teacher.cfg.data.num_leads).to(device)
    optimizer = AdamW(decoder.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    scheduler = build_scheduler(optimizer, total, warmup_steps=int(0.05 * total), min_ratio=0.01)
    amp = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        decoder.train()
        for batch in tqdm(train_loader, desc=f"decoder epoch {epoch}", leave=False):
            signals = to_device(batch[0], device, normalize)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                with torch.no_grad():
                    latents = teacher.encode_target(signals)
                loss = F.mse_loss(decoder(latents).float(), signals)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        scores = evaluate(decoder, teacher, val_loader, device, normalize, amp)
        print(f"epoch {epoch}: val r {scores['r']:.3f} | SNR {scores['snr_db']:.1f} dB | MSE {scores['mse']:.4f}")

    args.out = args.out or decoder_path(args.signal_checkpoint)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "decoder_state": decoder.state_dict(), "decoder_config": decoder.config,
        "signal_checkpoint": args.signal_checkpoint, "normalize": normalize, "ceiling": scores,
    }, args.out)
    print(f"-> {args.out}  (ceiling: teacher latents -> waveform r {scores['r']:.3f}, SNR {scores['snr_db']:.1f} dB)")


if __name__ == "__main__":
    main()
