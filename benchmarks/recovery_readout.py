"""Signal recovery from *frozen* image features through one shared readout: a fair comparison of objectives.

A model's own prediction head can only score models trained with latent
prediction: a contrastive-only model has an untrained head, so it recovers
nothing *by construction*, which says nothing about its features. Here every
image encoder is frozen and the same small readout is trained on top of its
patch tokens:

* 100 learned time queries, 2 cross-attention decoder layers (d = 256, 4
  heads), a learned position per image token (tokens LayerNormed); output =
  the teacher's normalised latent at each 100 ms step; loss 2 - 2 cos.
* Cross-attention starts *time-local*: a learnable additive bias, initialised
  as a Gaussian (sigma 1.5 token columns = 300 ms) around the column drawn at
  each step's time (the page's horizontal axis is time on every row). Without
  it (before 2026-11-19) attention starts uniform over the page, the readout
  learns the record but not the beat timing, and stays on a plateau at the
  mean latent (decoded r 0.00) or leaves it at a random epoch (r 0.29 / 0.50
  on three seeds of one recipe).
* Trained on the PTB-XL *training* split pages, fixed epochs, no model selection.
* The frozen latent decoder (the image model's teacher's own) turns the
  latents into a 12-lead waveform, scored on the *test* split per (lead, 2.5 s
  quarter), grouped by whether that window is drawn on the page.

Pages: the colour ECG-Image-Kit pages of ``benchmarks/kit_images.py`` (3 x 4 leads of 2.5 s + a lead II strip, cut to
the trace area): trained on ``kitrgb`` (degraded on random halves), tested on ``kitrgb`` and ``kitrgb_clean``. For
models trained with latent prediction the own-head numbers are reported next to the readout's.

Until 2026-11-12 the readout was trained on our own 2.5 s drawings with scan augmentation and also tested on them
("scan"); results written before that date (``recovery_readout_<tag>*``) used that protocol, and the gray kit
``kitcrop_scan`` set before 2026-11-10. ``recovery_probe.py`` (own head only, our pages) was removed on 2026-11-12.

    python benchmarks/recovery_readout.py --image-checkpoint checkpoints/meeti/best_image-jepa-<tag>.pt --tag <tag>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import merl_linear_probe as bench
from constants import LEAD_ORDER
from datasets.common import normalize_torch
from model.image_jepa import load_image_jepa
from model.latent_decoder import load_latent_decoder

TRAIN_PAGES = "kitrgb"
TEST_PAGES = ("kitrgb", "kitrgb_clean")
# The 3 x 4 page: row r, column q shows STANDARD_BLOCK[r][q] during quarter q of the recording; lead II runs below.
STANDARD_BLOCK = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))
RHYTHM_LEAD = "II"
QUARTERS = 4
LIMB = ("I", "II", "III", "aVR", "aVL", "aVF")
GROUPS = ("on_page", "off_derivable", "off_limb", "off_precordial")
RESAMPLES = 1000


def page_groups() -> np.ndarray:
    """``[12, 4]`` group of every (lead, quarter): drawn; not drawn but derivable from two drawn limb leads (Einthoven /
    Goldberger); other limb leads; precordial leads not drawn."""
    groups = np.zeros((len(LEAD_ORDER), QUARTERS), dtype=np.int64)
    shown = np.zeros_like(groups, dtype=bool)
    for row in STANDARD_BLOCK:
        for quarter, lead in enumerate(row):
            shown[LEAD_ORDER.index(lead), quarter] = True
    shown[LEAD_ORDER.index(RHYTHM_LEAD)] = True
    limb = np.array([lead in LIMB for lead in LEAD_ORDER])
    limb_shown = (shown & limb[:, None]).sum(axis=0)             # limb leads drawn in each quarter
    for lead in range(len(LEAD_ORDER)):
        for quarter in range(QUARTERS):
            if shown[lead, quarter]:
                continue
            groups[lead, quarter] = (1 if limb_shown[quarter] >= 2 else 2) if limb[lead] else 3
    return groups


def window_r(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Pearson r of every (record, lead, quarter): ``[B, 12, L]`` -> ``[B, 12, 4]``; NaN where the true window is flat."""
    b, leads, length = true.shape
    p, t = (x.float().reshape(b, leads, QUARTERS, length // QUARTERS) for x in (pred, true))
    p, t = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
    denominator = (p.square().sum(-1) * t.square().sum(-1)).sqrt()
    r = (p * t).sum(-1) / denominator.clamp(min=1e-8)
    return torch.where(t.square().sum(-1) > 1e-6, r, torch.full_like(r, float("nan")))


def interval(per_record: np.ndarray, draws: np.ndarray) -> Dict[str, float]:
    """Mean over records (NaN = record has no such window) with the 95 % interval of that mean."""
    valid = np.isfinite(per_record)
    values = np.where(valid, per_record, 0.0)
    replicates = values[draws].sum(axis=1) / np.maximum(valid[draws].sum(axis=1), 1)
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"value": float(values.sum() / valid.sum()), "ci95": [float(low), float(high)]}


class Readout(nn.Module):
    def __init__(self, d_in: int, grid: Tuple[int, int], steps: int, d_out: int, d: int = 256, layers: int = 2,
                 heads: int = 4, sigma: float = 1.5) -> None:
        """``grid``: (rows, cols) of the encoder's row-major token grid; ``sigma``: width of the initial time prior in
        token columns."""
        super().__init__()
        rows, cols = grid
        self.norm_in = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.randn(1, rows * cols, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, steps, d) * 0.02)
        column = torch.arange(rows * cols) % cols + 0.5                   # centre of each token's column
        drawn_at = (torch.arange(steps) + 0.5) * cols / steps              # column drawn at each step's time
        self.time_bias = nn.Parameter(-(drawn_at[:, None] - column[None]).square() / (2 * sigma ** 2))  # [steps, tokens]
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        memory = self.proj(self.norm_in(tokens)) + self.pos
        hidden = self.decoder(self.queries.expand(tokens.size(0), -1, -1), memory,
                              memory_mask=self.time_bias.to(memory.dtype))      # bf16 under autocast, as the attention
        return F.normalize(self.out(self.norm(hidden)).float(), dim=-1)


def drawn(dataset: str, layout: str, size: str):
    path = f"benchmarks/drawn/{dataset}_{layout}_{size}.npy"
    return bench.StoredImages(path), {int(r): i for i, r in enumerate(np.load(path + ".rows.npy"))}


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image-checkpoint", required=True)
    parser.add_argument("--decoder", default=None, help="default: the decoder of the image model's own teacher")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=0, help="first N train / test records only (smoke test)")
    parser.add_argument("--out-dir", default="benchmarks/results")
    parser.add_argument("--save-examples", type=int, default=0,
                        help="also save the true and decoded waveforms of the first N test records per page set "
                             "(<tag>_<pages>_examples.npz, for figures; 2026-11-25)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    # CPU: smoke tests only (--limit)
    torch.manual_seed(0)
    os.makedirs(args.out_dir, exist_ok=True)
    model = load_image_jepa(args.image_checkpoint, device).eval()
    decoder = load_latent_decoder(model.cfg.image.signal_checkpoint, device, args.decoder)
    mode = model.teacher.cfg.data.normalize
    size = f"{model.cfg.data.image_height}x{model.cfg.data.image_width}"

    _, specs = bench.load_specs(["ptbxl_super"])
    spec = specs["ptbxl_super"]
    split = {name: np.sort(spec["row"](spec["frames"][name]).dropna().astype(int).to_numpy()) for name in ("train", "test")}
    signals_all = np.load("cache/ptbxl/signals.npy", mmap_mode="r")
    images_train, position_train = drawn("ptbxl", TRAIN_PAGES, size)
    train_rows = np.array([r for r in split["train"] if r in position_train])
    if args.limit:
        train_rows = train_rows[: args.limit]

    def load(rows, images, position):
        raw = torch.from_numpy(np.stack([np.asarray(signals_all[r], dtype=np.float32) for r in rows])).to(device)
        pages = torch.from_numpy(np.stack([images[position[int(r)]] for r in rows])).to(device)
        return normalize_torch(raw, mode), pages

    readout, optimizer = None, None
    steps_total = args.epochs * ((len(train_rows) + args.batch_size - 1) // args.batch_size)
    rng = np.random.default_rng(0)
    for epoch in range(args.epochs):
        losses = []
        for rows in batches(rng.permutation(train_rows), args.batch_size):
            signals, pages = load(rows, images_train, position_train)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = model.encoder(pages).float()
                target = model.teacher.encode_target(signals).float()
            if readout is None:
                grid = tuple(model.encoder.grid)
                assert grid[0] * grid[1] == tokens.size(1), f"token grid {grid} vs {tokens.size(1)} tokens"
                readout = Readout(tokens.size(-1), grid, target.size(1), target.size(-1)).to(device)
                optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr, weight_decay=0.05)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps_total, pct_start=0.1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = (2 - 2 * (readout(tokens) * target).sum(-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}/{args.epochs}: readout loss {np.mean(losses):.4f} (cos {1 - np.mean(losses) / 2:.3f})", flush=True)
    readout.eval()

    payload = {"tag": args.tag, "checkpoint": args.image_checkpoint, "train_records": int(len(train_rows)),
               "train_pages": TRAIN_PAGES, "epochs": args.epochs, "own_head_trained": True,
               "readout": "time-local attention prior, sigma 1.5 columns (since 2026-11-19)", "pages": {}}
    lines = [f"{args.tag}: PTB-XL test, shared readout trained on {len(train_rows):,} {TRAIN_PAGES} training pages (frozen "
             "encoder). Pearson r between decoded and true voltage per (lead, 2.5 s quarter), mean over records [95 % interval].", ""]
    groups = page_groups()
    for name in TEST_PAGES:
        images, position = drawn("ptbxl", name, size)
        rows = np.array([r for r in split["test"] if r in position])
        if args.limit:
            rows = rows[: args.limit]
        sources = ["readout", "own_head", "ceiling"]
        quarter_r = {s: [] for s in sources}
        examples = {s: [] for s in ["true"] + sources}
        with torch.no_grad():
            for batch_rows in batches(rows, args.batch_size):
                signals, pages = load(batch_rows, images, position)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = {"readout": decoder(readout(model.encoder(pages).float())),
                           "ceiling": decoder(model.teacher.encode_target(signals))}
                    out["own_head"] = decoder(model.recover(pages).latents)
                for s in sources:
                    quarter_r[s].append(window_r(out[s], signals).cpu())
                keep = args.save_examples - sum(len(x) for x in examples["true"])
                if keep > 0:
                    for s, x in [("true", signals)] + [(s, out[s]) for s in sources]:
                        examples[s].append(x[:keep].float().cpu().numpy().astype(np.float16))
        if args.save_examples:
            saved = {s: np.concatenate(v) for s, v in examples.items()}
            np.savez_compressed(os.path.join(args.out_dir, f"recovery_readout_{args.tag}_{name}_examples.npz"),
                                rows=rows[: len(saved["true"])], normalize=str(mode), groups=page_groups(),
                                leads=np.array(LEAD_ORDER), **saved)
        quarter_r = {k: torch.cat(v).numpy() for k, v in quarter_r.items()}
        n = len(rows)
        draws = np.random.default_rng(bench.BOOTSTRAP_SEED).integers(0, n, size=(RESAMPLES, n))
        payload["pages"][name] = {"test_records": n}
        lines += [f"**{name}** ({n:,} records)", "", "| Group | cells | " + " | ".join(sources) + " |",
                  "|---|---|" + "---|" * len(sources)]
        for index, group in enumerate(GROUPS):
            cells = groups == index
            if not cells.any():
                continue
            row = [group, str(int(cells.sum()))]
            payload["pages"][name][group] = {}
            for s in sources:
                with np.errstate(invalid="ignore"):
                    per_record = np.nanmean(np.where(cells[None], quarter_r[s], np.nan).reshape(n, -1), axis=1)
                stat = interval(per_record, draws)
                payload["pages"][name][group][s] = stat
                row.append(f"{stat['value']:.3f} [{stat['ci95'][0]:.3f}, {stat['ci95'][1]:.3f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        np.savez_compressed(os.path.join(args.out_dir, f"recovery_readout_{args.tag}_{name}.npz"), rows=rows,
                            **{f"quarter_r/{k}": v.astype(np.float32) for k, v in quarter_r.items()})
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, f"recovery_readout_{args.tag}.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with open(os.path.join(args.out_dir, f"recovery_readout_{args.tag}.md"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
