"""Linear probing on the MERL / D-BETA benchmark (the protocol of every number in the paper).

* **Benchmark** -- MERL's splits and labels (Liu et al., ICML 2024; reused unchanged by D-BETA, ICML 2025), read from
  their CSVs in ``benchmarks/merl_splits``: PTB-XL super / sub / form / rhythm, CPSC2018 and CSN, 1 / 10 / 100 % of the
  training split drawn with MERL's own ``train_test_split(train_size=r/100, random_state=42)``.
* **CPSC2018** -- MERL keeps its first 5 s; we fill the rest by repeating them instead of zero padding (zeros never
  appear in pretraining). ``--cpsc-full`` uses the first 10 s (every image row: a page holds 10 s). The 10 records
  shorter than 10 s are filled the same way (``record_lengths``).
* **Probe** -- frozen encoder, mean-pooled features standardised with training statistics, one linear layer, BCE,
  Adam (lr 1e-3, weight decay 1e-4), batch 128, 200 epochs; the epoch is picked on the validation macro AUROC and the
  test AUROC at that epoch is reported (``test_at_best_val``). ``max_test`` (best test epoch, as MERL / D-BETA report)
  is stored only to sit next to the published tables. ``--recipe merl_code / dbeta_table10`` re-probe saved features
  with the published probes' settings (``RECIPES``), only to explain the published numbers.
* **Images** -- the benchmark has no images: every record is drawn by ECG-Image-Kit (``benchmarks/kit_images.py``,
  192 x 800 colour pages, ``kitrgb`` degraded / ``kitrgb_clean`` undegraded) and read from ``benchmarks/drawn``.
  Features are the mean of the ViT's patch tokens.
* **Statement scores** (``--statement-scores concat|only``) -- the teacher's frozen head scores the cart's 187
  statements; ``concat`` gives the probe [mean token, 187 logits], ``only`` the logits. Signal: the head on the mean
  token of the context (default) or EMA target (``--statement-branch target``) encoder; image: the head on
  ``s`` x the mean of the predicted teacher latents (``STATEMENT_SCALE``).
* **Digitized signals** -- ``--signals-root`` reads digitized pages, ``--page-windows`` keeps only what the page prints
  (a perfect digitizer), ``--observed-only`` centres and scales over the observed samples (``observed_input.py``).
* **Real noise** (``--test-noise bw|em|ma --test-snr DB``) -- MIT-BIH Noise Stress Test Database noise added to the test
  records only, so probes fitted on clean ECGs are tested on noisy ones (``datasets/nstdb.py``; signal encoders only).
* **Uncertainty** -- 1,000 bootstrap resamples of the test records (95 % percentile intervals), drawn once per dataset
  from the split files only, so two runs are paired (``benchmarks/compare_bootstrap.py A B``).
* **Labels** -- macro AUROC and AUPRC over the labels with >= ``--min-test-positives`` (10) positive test records
  (Berger et al., "Evaluation of ECG Representations Must Be Fixed"); the same numbers over all labels are stored
  too (``--all-labels`` makes them the printed headline).
* **Saved features** (``--features FILE``) -- probe features an encoder script saved (the baselines,
  ``benchmarks/baselines/*_features.py``) instead of encoding.

Known deviation: one CSN training record of MERL's split (JS01052, of 16,546) has a corrupt header in the official
release and is skipped.

    python benchmarks/merl_linear_probe.py --checkpoint <teacher .pt> --seeds 42 43 44 --tag teacher
    python benchmarks/merl_linear_probe.py --checkpoint <teacher .pt> --cpsc-full --statement-scores concat --statement-branch target --seeds 42 43 44 --tag teacher_stmtscores_ema
    python benchmarks/merl_linear_probe.py --image-checkpoint <student .pt> --layout kitrgb --cpsc-full --seeds 42 43 44 --tag image_on_kitrgb
    python benchmarks/merl_linear_probe.py --features benchmarks/features/baselines/<name>.npz --seeds 42 43 44 --tag baseline_<name>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import zlib
from pathlib import Path
from functools import partial
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets import nstdb
from datasets.common import normalize
from datasets.meeti import decode_image
from model.image_jepa import load_image_jepa, load_signal_teacher

SPLITS = Path(__file__).resolve().parent / "merl_splits"
# task -> (csv prefix, our cache, CSV id column, id -> our record_id, first label column)
TASKS: Dict[str, Tuple[str, str, str, callable, int]] = {
    "ptbxl_super": ("ptbxl/super_class/ptbxl_super_class", "ptbxl", "ecg_id", str, 6),
    "ptbxl_sub": ("ptbxl/sub_class/ptbxl_sub_class", "ptbxl", "ecg_id", str, 6),
    "ptbxl_form": ("ptbxl/form/ptbxl_form", "ptbxl", "ecg_id", str, 6),
    "ptbxl_rhythm": ("ptbxl/rhythm/ptbxl_rhythm", "ptbxl", "ecg_id", str, 6),
    "cpsc2018": ("icbeb/icbeb", "cpsc2018", "filename", str, 7),
    "csn": ("chapman/chapman", "csn", "ecg_path", lambda p: p.rsplit("/", 1)[-1].replace(".mat", ""), 3),
}
DEFAULT_TASKS = ("ptbxl_super", "ptbxl_sub", "ptbxl_form", "ptbxl_rhythm", "cpsc2018", "csn")   # the MERL / D-BETA 18 cells
RATIOS = (1, 10, 100)
# Published linear-probe AUROC (D-BETA Table 2): task -> ratio -> value.
PUBLISHED = {
    "MERL": {"ptbxl_super": (82.39, 86.27, 88.67), "ptbxl_sub": (64.90, 80.56, 84.72), "ptbxl_form": (58.26, 72.43, 79.65),
             "ptbxl_rhythm": (53.33, 82.88, 88.34), "cpsc2018": (70.33, 85.32, 90.57), "csn": (66.60, 82.74, 87.95)},
    "D-BETA": {"ptbxl_super": (83.15, 88.36, 90.11), "ptbxl_sub": (77.74, 82.92, 85.15), "ptbxl_form": (70.10, 78.91, 83.98),
               "ptbxl_rhythm": (86.61, 92.83, 96.71), "cpsc2018": (85.46, 91.35, 94.92), "csn": (80.04, 87.36, 90.71)},
}


class CacheRows(Dataset):
    """Rows of a float16 waveform cache (raw mV), turned into encoder input by ``transform``."""

    def __init__(self, cache: str, rows: np.ndarray, first_samples: Optional[int], transform: Callable,
                 lengths: Optional[np.ndarray] = None, keep_mask: Optional[np.ndarray] = None,
                 noise: Optional[Tuple[str, str, float, frozenset]] = None) -> None:
        self.cache, self.rows, self.first, self.transform = cache, rows, first_samples, transform
        self.noise = noise   # (dataset, NSTDB kind, SNR dB, test rows): real noise on the test records (--test-noise)
        self.lengths = lengths   # samples of real signal per item (record_lengths); None = every record is 10 s
        self.keep_mask = keep_mask   # [12, 5000] bool: zero the rest (--page-windows)
        self._signals = None

    def __len__(self) -> int:
        return len(self.rows)

    def _kept(self, i: int, length: int) -> Optional[int]:
        """Samples of real signal in item ``i``: MERL's CPSC2018 cut, or a record shorter than 10 s. None = all of it."""
        if self.first:
            return self.first
        if self.lengths is not None and self.lengths[i] < length:
            return int(self.lengths[i])
        return None

    def __getitem__(self, i: int) -> torch.Tensor:
        if self._signals is None:
            self._signals = np.load(self.cache, mmap_mode="r")
        x = np.asarray(self._signals[self.rows[i]], dtype=np.float32).copy()
        keep = self._kept(i, x.shape[1])
        if keep:
            x[:, keep:] = 0.0  # MERL's CPSC2018 cut to 5 s, or the cache's zero padding (refilled below)
        if self.noise is not None and int(self.rows[i]) in self.noise[3]:   # before the refill: the repeat carries it
            dataset, kind, snr, _ = self.noise
            x += nstdb.record_noise(kind, dataset, int(self.rows[i]), snr, x, valid=keep)
        if keep:   # fill back to 10 s by repeating the kept (and noised) part: no new information
            rest = x.shape[1] - keep
            x[:, keep:] = np.tile(x[:, :keep], (1, -(-rest // keep)))[:, :rest]
        if self.keep_mask is not None:   # after the refill: the page prints the repeated record
            x[:, :self.keep_mask.shape[1]] *= self.keep_mask
        return self.transform(np.nan_to_num(x))


def page_windows_mask(samples: int = 5000) -> np.ndarray:
    """[12, samples] bool: what the kit's 3 x 4 + lead II page prints (cache lead order). Lead II: the 10 s strip; the
    others 2.5 s, column c (I-III, aVR-aVF, V1-V3, V4-V6) at 2.5 c s (benchmarks/kit_images.py)."""
    mask = np.zeros((12, samples), dtype=np.float32)
    quarter = samples // 4
    for lead, column in enumerate([0, None, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]):
        if column is None:
            mask[lead] = 1.0
        else:
            mask[lead, quarter * column : quarter * (column + 1)] = 1.0
    return mask


PAGE_WINDOWS = page_windows_mask()


def record_lengths(dataset: str, rows: Sequence[int], length: int = 5000) -> Optional[np.ndarray]:
    """Samples of real signal per cache row (at most ``length``), from the index; None if every record is that long.

    Only CPSC2018 has shorter records (10 of 6,877, down to 6 s); the cache zero-pads them. They are filled by
    repeating the record (``CacheRows``), the same rule as the 5 s cut, and ``benchmarks/kit_images.py`` draws
    them the same way."""
    with open(f"cache/{dataset}/index.json", "r", encoding="utf-8") as handle:
        records = json.load(handle)["records"]
    lengths = np.array([min(int(records[r].get("raw_signal_length", length)), length) for r in rows], dtype=np.int64)
    return lengths if (lengths < length).any() else None


def signal_input(x: np.ndarray, mode: str) -> torch.Tensor:
    """Normalised the way the signal encoder was trained."""
    return torch.from_numpy(normalize(x[None], mode)[0])


# Pages drawn by ECG-Image-Kit (benchmarks/kit_images.py). kitrgb: ECG-Scan-style (colour, cut, wrinkles / augmentation on
# random halves; 2026-11-09), kitrgb_clean: the same pages undegraded. The gray kit sets (deleted 2026-11-10) and our
# own drawings (meeti, standard, standard_kitscale; code removed 2026-11-12) are gone; their results stay.
KIT_LAYOUTS = ("kitrgb", "kitrgb_clean")


def image_input(x: np.ndarray, size: Tuple[int, int] = (192, 800), layout: str = "kitrgb") -> torch.Tensor:
    """Pages are only read from disk (``drawn_images``); a record without a stored page lands here."""
    raise SystemExit(f"--layout {layout} only reads stored pages: draw them first with benchmarks/kit_images.py "
                     "(third_party/kit-venv/bin/python benchmarks/kit_images.py benchmark --dataset <name> [--clean]).")


# s of the image + statement-scores route, per signal teacher: the mean token length of the statement head's input
# (2,048 MIMIC validation records).
STATEMENT_SCALE = {"best_mimic_jepa_block_v2_localglobal_w5_art_stmt_pred8_mask0.7_lr3e-4_ep10.pt": 23.12091064453125}


def statement_scale(signal_checkpoint: str) -> float:
    name = os.path.basename(signal_checkpoint)
    if name not in STATEMENT_SCALE:
        raise SystemExit(f"no STATEMENT_SCALE for the teacher {name}: measure the mean length of its statement head's input and add it")
    return STATEMENT_SCALE[name]


statement_note = lambda args: {"concat": " + 187 statement logits", "only": ", 187 statement logits only"}.get(
    getattr(args, "statement_scores", "off"), "")


def statement_embed(args, base: Callable, scores: Callable) -> Callable:
    """``--statement-scores``: [base features, 187 statement logits] (concat) or the logits alone (only)."""
    if args.statement_scores == "only":
        return lambda x: scores(x).float()
    return lambda x: torch.cat([base(x).float(), scores(x).float()], dim=-1)


def build_encoder(args, device: torch.device) -> Tuple[Callable, Callable, str]:
    """``(transform, embed, description)``: raw signal -> encoder input; input batch -> ``[B, D]`` features."""
    if args.checkpoint:
        model = load_signal_teacher(args.checkpoint, device)
        embed = lambda x: model.extract_features(x, use_teacher=True).mean(dim=1)
        if getattr(args, "statement_scores", "off") != "off":
            if model.statement_head is None:
                raise SystemExit(f"{args.checkpoint} has no statement head")
            head = model.statement_head   # trained on the mean of the context encoder's tokens
            ema = getattr(args, "statement_branch", "context") == "target"   # or read it through the EMA (target) encoder
            embed = statement_embed(args, embed, lambda x: head(model.extract_features(x, use_teacher=ema).float().mean(dim=1)))
        to_input = signal_input
        if getattr(args, "observed_only", False):   # digitized / windowed signals: centring and scale over the observed samples
            import observed_input
            observed_input.use_observed(model)
            to_input = observed_input.signal_input
        return (partial(to_input, mode=model.cfg.data.normalize), embed,
                ("signal (observed samples only)" if to_input is not signal_input else "signal") + statement_note(args)
                + (" (statement head on the EMA encoder)" if getattr(args, "statement_branch", "context") == "target"
                   and getattr(args, "statement_scores", "off") != "off" else ""))
    layout = getattr(args, "layout", "kitrgb")
    model = load_image_jepa(args.image_checkpoint, device)
    embed = lambda x: model.encoder(x).mean(dim=1)   # the mean of the ViT's patch tokens
    if getattr(args, "statement_scores", "off") != "off":   # one pass: recover() returns the mean patch token too
        head, scale = model.teacher.statement_head, statement_scale(model.cfg.image.signal_checkpoint)
        if head is None:
            raise SystemExit(f"the teacher of {args.image_checkpoint} has no statement head")
        def embed(x):
            r = model.recover(x)
            logits = head(scale * r.latents.mean(dim=1)).float()
            return logits if args.statement_scores == "only" else torch.cat([r.features.float(), logits], dim=-1)
    size = (model.cfg.data.image_height, model.cfg.data.image_width)
    transform = partial(image_input, size=size, layout=layout)
    transform.drawing = f"{layout}_{size[0]}x{size[1]}"   # what encode_records may keep on disk
    return transform, embed, f"image (encoder features, {layout} layout){statement_note(args)}"


@torch.no_grad()
def features(embed: Callable, dataset: Dataset, device: torch.device, batch_size: int, workers: int) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    out = []
    for x in tqdm(loader, desc="features", leave=False):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y = embed(x.to(device))
            out.append(y.float().cpu())
    return torch.cat(out)


def macro_auc(truth: np.ndarray, scores: np.ndarray) -> float:
    keep = [i for i in range(truth.shape[1]) if 0 < truth[:, i].sum() < len(truth)]
    return float(roc_auc_score(truth[:, keep], scores[:, keep], average="macro") * 100)


def class_auc(truth: np.ndarray, scores: np.ndarray) -> List[float]:
    """AUROC (x100) of each class; NaN for a class with a single label value in ``truth``."""
    return [float(roc_auc_score(truth[:, i], scores[:, i]) * 100) if 0 < truth[:, i].sum() < len(truth) else float("nan")
            for i in range(truth.shape[1])]


BOOTSTRAP_SEED = 0  # fixed: the same resamples in every run is what makes two runs paired


def bootstrap_weights(dataset: str, n_records: int, n_boot: int) -> np.ndarray:
    """``[n_boot, n_records]``: how often each test record of ``dataset`` falls in each resample.

    Drawing ``n_records`` with replacement and scoring the draw equals scoring
    the original records with these counts as weights (``weighted_auc``).
    """
    rng = np.random.default_rng([BOOTSTRAP_SEED, zlib.crc32(dataset.encode())])
    drawn = rng.integers(0, n_records, size=(n_boot, n_records)) + np.arange(n_boot)[:, None] * n_records
    return np.bincount(drawn.ravel(), minlength=n_boot * n_records).reshape(n_boot, n_records)


def weighted_auc(truth: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """AUROC (x100) of each class under each row of record weights: ``[n, C]``, ``[n, C]``, ``[B, n]`` -> ``[B, C]``.

    The weighted Mann-Whitney statistic: each positive is credited the weight
    of the negatives scored below it plus half of those tied with it, which
    is exactly ``roc_auc_score`` on the resample the weights stand for. NaN
    where a resample holds a single label value of a class.
    """
    weights = weights.double()
    out = torch.full((weights.size(0), truth.size(1)), float("nan"), dtype=torch.float64, device=weights.device)
    for c in range(truth.size(1)):
        positive = truth[:, c] > 0.5
        _, group = torch.unique(scores[:, c], return_inverse=True)  # tie groups, in ascending score order
        w_pos, w_neg = weights * positive, weights * ~positive
        neg_in_group = torch.zeros(weights.size(0), int(group.max()) + 1, dtype=torch.float64, device=weights.device)
        neg_in_group.index_add_(1, group, w_neg)
        credit = (neg_in_group.cumsum(dim=1) - 0.5 * neg_in_group)[:, group]
        pairs = w_pos.sum(dim=1) * w_neg.sum(dim=1)
        out[:, c] = torch.where(pairs > 0, (w_pos * credit).sum(dim=1) / pairs.clamp(min=1), out[:, c]) * 100
    return out


METRICS = ("auroc", "auprc")
LABEL_SETS = ("all", "clean")  # every label | only labels with >= min_test_positives positive test records
REPLICATE_KEY = {"auroc": "classes", "auprc": "auprc_classes"}  # "<task>/<ratio>/<key>" in <tag>_bootstrap.npz


def cell_value(cell: Dict, metric: str, labels: str) -> Tuple[float, Optional[List[float]]]:
    """``(macro value, 95% interval or None)`` of one task x label-fraction cell of a results JSON."""
    if labels == "clean":
        value = cell["clean"][metric]
        return (float("nan") if value is None else value[0]), cell["clean"].get(f"{metric}_ci95")
    if metric == "auroc":
        return cell["test_at_best_val"][0], cell.get("ci95")
    return cell["auprc"][0], cell.get("auprc_ci95")


def results_mask(task_results: Dict, labels: str) -> np.ndarray:
    """Which classes of a task a macro average runs over, from the task's block of a results JSON."""
    positives = np.array(list(task_results["test_positives"].values()))
    valid = (positives > 0) & (positives < task_results["test_records"])
    return valid & (positives >= task_results["min_test_positives"]) if labels == "clean" else valid


def macro_replicates(classes: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``[N, C]`` per-class bootstrap replicates -> ``[N]`` macro over the kept classes present in each resample."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.asarray(classes, dtype=np.float64)[:, keep], axis=1)


def interval(replicates: np.ndarray) -> List[float]:
    """95 % percentile interval of bootstrap replicates (NaN replicates ignored)."""
    kept = replicates[np.isfinite(replicates)]
    return [float(v) for v in np.percentile(kept, [2.5, 97.5])] if len(kept) else [float("nan")] * 2


def class_ap(truth: np.ndarray, scores: np.ndarray) -> List[float]:
    """Average precision (x100) of each class; NaN for a class with a single label value in ``truth``."""
    return [float(average_precision_score(truth[:, i], scores[:, i]) * 100) if 0 < truth[:, i].sum() < len(truth) else float("nan")
            for i in range(truth.shape[1])]


def weighted_ap(truth: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Average precision (x100) of each class under each row of record weights; shapes as ``weighted_auc``.

    ``sum_k (R_k - R_{k-1}) * P_k`` over the distinct scores, highest first --
    ``average_precision_score`` on the resample the weights stand for. NaN
    where a resample holds a single label value of a class (as the AUROC).
    """
    weights = weights.double()
    out = torch.full((weights.size(0), truth.size(1)), float("nan"), dtype=torch.float64, device=weights.device)
    for c in range(truth.size(1)):
        positive = truth[:, c] > 0.5
        _, group = torch.unique(scores[:, c], return_inverse=True)  # tie groups, in ascending score order
        groups = int(group.max()) + 1
        pos = torch.zeros(weights.size(0), groups, dtype=torch.float64, device=weights.device).index_add_(1, group, weights * positive)
        every = torch.zeros(weights.size(0), groups, dtype=torch.float64, device=weights.device).index_add_(1, group, weights)
        at_or_above = lambda x: x.sum(dim=1, keepdim=True) - x.cumsum(dim=1) + x   # weight scored >= each group
        precision = at_or_above(pos) / at_or_above(every).clamp(min=1e-12)
        total_pos, total = pos.sum(dim=1), every.sum(dim=1)
        valid = (total_pos > 0) & (total_pos < total)
        out[:, c] = torch.where(valid, (pos * precision).sum(dim=1) / total_pos.clamp(min=1e-12), out[:, c]) * 100
    return out


# Probe recipes. "ours" is the protocol at the top; the other two re-create the published probes on the same saved
# features, to explain why our runs of MERL and D-BETA score higher than their papers:
#   merl_code      MERL's released finetune/main_single.py with its sub_script settings: batch 16, Adam lr 1e-3
#                  (weight decay 1e-4, its default), 100 epochs, fp16 autocast + GradScaler, no feature
#                  standardisation, and MultiStepLR(milestones=[40], gamma=0.1) stepped after every batch and again
#                  after every epoch, so the rate drops to 1e-4 after the first 40 batches. Not reproducible from
#                  saved features: its frozen ResNet runs in train mode (BatchNorm statistics adapt, dropout on).
#   dbeta_table10  D-BETA's Table 10 (Adam, lr 1e-3, batch 128, 200 epochs) = ours without the standardisation.
RECIPES = {
    "ours": {"standardise": True, "batch": 128, "epochs": None, "step_lr": False, "amp": False},
    "merl_code": {"standardise": False, "batch": 16, "epochs": 100, "step_lr": True, "amp": True},
    "dbeta_table10": {"standardise": False, "batch": 128, "epochs": 200, "step_lr": False, "amp": False},
}


def probe(train: Tuple, val: Tuple, test: Tuple, device: torch.device, epochs: int, seed: int,
          recipe: str = "ours") -> Dict[str, object]:
    """D-BETA/MERL linear probe; returns test AUROC at the best-val epoch and the max over epochs.

    ``per_class`` is the test AUROC of every class at that same best-val epoch
    (the macro numbers hide which diagnoses a representation is weak on),
    ``per_class_auprc`` its average precision, and ``scores`` the test
    predictions both were computed from (for the bootstrap). The epoch is
    always chosen on the val macro AUROC over all classes.
    """
    torch.manual_seed(seed)
    (xtr, ytr), (xva, yva), (xte, yte) = train, val, test
    if RECIPES[recipe]["standardise"]:
        mean, std = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
        xtr, xva, xte = ((x - mean) / std for x in (xtr, xva, xte))
    head = nn.Linear(xtr.size(-1), ytr.size(1)).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size, amp = RECIPES[recipe]["batch"], RECIPES[recipe]["amp"] and device.type == "cuda"
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40], gamma=0.1) if RECIPES[recipe]["step_lr"] else None
    scaler = torch.amp.GradScaler(device.type, enabled=amp)   # disabled: scale/step/update are plain backward/step
    loss_fn = nn.BCEWithLogitsLoss()
    xtr, ytr = xtr.to(device), ytr.to(device)
    n_train = xtr.size(0)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def scores_of(x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return torch.cat([torch.sigmoid(head(b.to(device).float())) for b in x.split(1024)]).cpu().numpy()

    best_val, test_at_best, max_test, per_class, scores = -1.0, 0.0, 0.0, [], None
    for _ in range(epochs):
        head.train()
        for batch in torch.randperm(n_train, generator=generator).split(batch_size):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(head(xtr[batch].float()), ytr[batch])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()   # MERL's code: after every batch ...
        if scheduler is not None:
            scheduler.step()       # ... and once more after every epoch
        head.eval()
        va = macro_auc(yva.numpy(), scores_of(xva))
        test_scores = scores_of(xte)
        te = macro_auc(yte.numpy(), test_scores)
        max_test = max(max_test, te)
        if va > best_val:
            best_val, test_at_best, per_class, scores = va, te, class_auc(yte.numpy(), test_scores), test_scores
    return {"test_at_best_val": test_at_best, "max_test": max_test, "best_val": best_val, "per_class": per_class,
            "per_class_auprc": class_ap(yte.numpy(), scores), "scores": scores}


def load_task(task: str, cache_ids: Dict[str, Dict[str, int]]) -> Dict[str, object]:
    prefix, dataset, id_column, to_id, first_label = TASKS[task]
    ids = cache_ids[dataset]
    frames = {split: pd.read_csv(SPLITS / f"{prefix}_{split}.csv") for split in ("train", "val", "test")}
    classes = list(frames["train"].columns[first_label:])
    return {"frames": frames, "classes": classes, "dataset": dataset,
            "row": lambda frame: frame[id_column].map(to_id).map(ids)}


def write_report(payload: Dict, out_dir: str) -> str:
    """``<tag>.json`` and ``<tag>.md`` from a results payload; the headline label set leads the table."""
    results, means, tag, headline = payload["results"], payload["means"], payload["tag"], payload["headline_labels"]
    tasks = list(results)
    ratios = [int(r[:-1]) for r in results[tasks[0]] if r.endswith("%")]
    cells = [(t, r) for t in tasks for r in ratios]
    resamples = payload.get("bootstrap", {}).get("resamples", 0)
    minimum = results[tasks[0]]["min_test_positives"]
    value = lambda t, r, metric, labels: cell_value(results[t][f"{r}%"], metric, labels)[0]
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    # Markdown table in D-BETA Table 2 layout: published rows, then ours.
    header = "| Method | " + " | ".join(f"{t} {r}%" for t, r in cells) + " |"
    lines = [header, "|" + "---|" * (1 + len(cells))]
    for name, table in PUBLISHED.items():
        if not any(t in table for t, _ in cells):   # a run on tasks nothing published covers
            continue
        lines.append(f"| {name} (published) | " + " | ".join(
            f"{table[t][RATIOS.index(r)]:.2f}" if t in table else "–" for t, r in cells) + " |")
    lines.append(f"| **{tag}** (max test, MERL protocol, all labels) | " + " | ".join(
        f"{results[t][f'{r}%']['max_test'][0]:.2f}" for t, r in cells) + " |")
    described = {"all": "all labels", "clean": f"labels with >= {minimum} test positives"}
    order = [(m, l) for l in ((headline,) + tuple(x for x in LABEL_SETS if x != headline)) for m in METRICS]
    for metric, labels in order:
        what = "test @ best val" if (metric, labels) == ("auroc", "all") else f"{metric.upper()}, {described[labels]}"
        lines.append(f"| **{tag}** ({what}) | " + " | ".join(f"{value(t, r, metric, labels):.2f}" for t, r in cells) + " |")
        if resamples:
            lines.append(f"| **{tag}** ({what}, 95% CI) | " + " | ".join(
                "{:.2f}–{:.2f}".format(*cell_value(results[t][f"{r}%"], metric, labels)[1]) for t, r in cells) + " |")
    lines.append("")
    for metric, labels in order:
        mean = means[f"{metric}_{labels}"]["all"]
        spread = f" (95% CI {mean['ci95'][0]:.2f}–{mean['ci95'][1]:.2f}; {resamples} test-set resamples)" if resamples else ""
        lines.append(f"Mean of the {len(cells)} cells, {metric.upper()}, {described[labels]}: {mean['value']:.2f}{spread}.")
    excluded = {t: results[t]["excluded"] for t in tasks if results[t]["excluded"]}
    if excluded:
        lines.append("")
        lines.append(f"Labels with fewer than {minimum} test positives: "
                     + "; ".join(f"{t}: {', '.join(names)}" for t, names in excluded.items()) + ".")
    table = "\n".join(lines)
    with open(os.path.join(out_dir, f"{tag}.md"), "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    return table


def load_specs(tasks: List[str]) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict]]:
    """``(cache_ids, specs)``: each dataset's record id -> cache row, and each task's split frames and classes."""
    cache_ids = {}
    for dataset in {TASKS[t][1] for t in tasks}:
        with open(f"cache/{dataset}/index.json", "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload["records"] if isinstance(payload, dict) else payload
        cache_ids[dataset] = {str(r["record_id"]): i for i, r in enumerate(records)}

    specs = {task: load_task(task, cache_ids) for task in tasks}
    return cache_ids, specs


class StoredImages:
    """Drawings kept on disk: ``stored[i]`` is the uint8 ``[H, W]`` image.

    Two forms, the same pixels bit for bit: raw (``<name>.npy``, as drawn) or
    lossless WebP (``<name>.webp`` + ``<name>.webp.index.npy``, written by
    ``benchmarks/compress_drawn.py``; 6 to 36 times smaller for clean pages).
    Opened on first use, so it can be handed to loader workers.
    """

    def __init__(self, path: str) -> None:
        self.path, self._raw, self._blob, self._index = path, None, None, None
        self.colour = "_kitrgb" in os.path.basename(path)   # colour kit pages (WebP has no gray mode to tell)

    @staticmethod
    def exists(path: str) -> bool:
        return os.path.exists(path) or os.path.exists(path[:-4] + ".webp")

    def __getitem__(self, i: int) -> np.ndarray:
        if self._raw is None and self._blob is None:
            if os.path.exists(self.path):
                self._raw = np.load(self.path, mmap_mode="r")
            else:
                self._blob = np.memmap(self.path[:-4] + ".webp", dtype=np.uint8, mode="r")
                self._index = np.load(self.path[:-4] + ".webp.index.npy")
        if self._raw is not None:
            return np.array(self._raw[i])
        offset, length = self._index[i]
        return decode_image(bytes(self._blob[offset : offset + length]), self.colour)


class DrawnRows(Dataset):
    """Images already drawn and kept on disk (``drawn_images``): item ``i`` is stored image ``indices[i]``, uint8 ``[H, W]``."""

    def __init__(self, path: str, indices: np.ndarray) -> None:
        self.indices, self.images = np.asarray(indices, dtype=np.int64), StoredImages(path)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self.images[int(self.indices[i])])


def drawn_images(dataset: Dataset, rows: List[int], path: str, workers: int) -> Dataset:
    """``dataset`` (which draws each record) backed by a file of its drawings, made on first use.

    Drawing a record takes ~70 ms of CPU and every image benchmark needs the
    same ~52,000 drawings, so they are kept (``benchmarks/drawn/``). The file
    is used whenever it holds every record asked for, each read through its
    own position in the file -- so a run on some of the tasks reads the
    drawings of a full run instead of replacing them. It is drawn again only
    if a record is missing.
    """
    wanted = np.asarray(rows, dtype=np.int64)
    stored = np.load(path + ".rows.npy") if StoredImages.exists(path) and os.path.exists(path + ".rows.npy") else None
    if stored is not None and np.isin(wanted, stored).all():
        position = {int(r): i for i, r in enumerate(stored)}
        return DrawnRows(path, [position[int(r)] for r in wanted])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    first = dataset[0]
    temporary = path[:-4] + ".partial.npy"
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(wanted), *first.shape))
    at = 0
    for batch in tqdm(DataLoader(dataset, batch_size=64, num_workers=workers), desc="drawing", leave=False):
        out[at : at + len(batch)] = batch.numpy()
        at += len(batch)
    out.flush()
    del out
    # The record list goes first and comes back last: while the images are being swapped there is no list,
    # so a reader draws again instead of pairing the new images with the old list. A compressed copy of the
    # old drawings (compress_drawn.py) would be stale, so it goes too.
    for stale in (path + ".rows.npy", path[:-4] + ".webp", path[:-4] + ".webp.index.npy"):
        if os.path.exists(stale):
            os.remove(stale)
    os.replace(temporary, path)
    np.save(path + ".rows.npy", wanted)
    return DrawnRows(path, np.arange(len(wanted)))


def encode_records(specs: Dict[str, Dict], transform: Callable, embed: Callable, device: torch.device,
                   batch_size: int, workers: int, cpsc_full: bool = False,
                   drawn_dir: Optional[str] = "benchmarks/drawn",
                   signals_root: Optional[str] = None, page_windows: bool = False,
                   test_noise: Optional[Tuple[str, float]] = None
                   ) -> Dict[str, Tuple[Dict[int, int], torch.Tensor]]:
    """Per dataset: ``(cache row -> position, features [n, D])`` for every record any of its tasks uses."""
    # Features once per record: PTB-XL's four tasks and all label fractions share them.
    feats: Dict[str, Tuple[Dict[int, int], torch.Tensor]] = {}
    for dataset in sorted({spec["dataset"] for spec in specs.values()}):
        rows = sorted({int(r) for spec in specs.values() if spec["dataset"] == dataset
                       for frame in spec["frames"].values() for r in spec["row"](frame).dropna()})
        first = None if (dataset != "cpsc2018" or cpsc_full) else 2500
        print(f"{dataset}: encoding {len(rows):,} records", flush=True)
        noise = None
        if test_noise is not None:   # the deployment case: probes fitted on clean ECGs, tested on noisy ones
            test_rows = frozenset(int(r) for spec in specs.values() if spec["dataset"] == dataset
                                  for r in spec["row"](spec["frames"]["test"]).dropna())
            noise = (dataset, test_noise[0], test_noise[1], test_rows)
        lengths = None if first else record_lengths(dataset, rows)   # records shorter than 10 s: repeated (CPSC2018)
        cache = f"cache/{dataset}/signals.npy"
        if signals_root:   # digitized pages: the page already holds the repeated record, so no refill
            cache, lengths = os.path.join(signals_root, dataset, "signals.npy"), None
        records = CacheRows(cache, np.asarray(rows, dtype=np.int64), first, transform,
                            lengths, PAGE_WINDOWS if page_windows else None, noise)
        drawing = getattr(transform, "drawing", None)   # image encoders only
        if drawing and drawn_dir:
            suffix = "_first5s_repeat" if first else "_repeat" if lengths is not None else ""
            records = drawn_images(records, rows, os.path.join(drawn_dir, f"{dataset}_{drawing}{suffix}.npy"), workers)
        x = features(embed, records, device, batch_size, workers)
        feats[dataset] = ({row: i for i, row in enumerate(rows)}, x)
    return feats


def evaluate(args, kind: str, cache_ids: Dict, specs: Dict[str, Dict], feats: Dict, device: torch.device) -> None:
    """Probe every task and label fraction on ``feats``; write ``<tag>.json`` / ``.md`` and the bootstrap replicates."""
    # Bootstrap: one set of resamples per dataset, over the test records of *all* its tasks
    # (not only --tasks), so a partial run is still paired with a full one.
    resamples: Dict[str, Tuple[Dict[int, int], torch.Tensor]] = {}
    if args.bootstrap:
        for dataset in sorted({spec["dataset"] for spec in specs.values()}):
            rows = set()
            for task in (t for t in TASKS if TASKS[t][1] == dataset):
                other = specs.get(task) or load_task(task, cache_ids)
                rows.update(int(r) for r in other["row"](other["frames"]["test"]).dropna())
            rows = sorted(rows)
            weights = bootstrap_weights(dataset, len(rows), args.bootstrap)
            resamples[dataset] = ({row: i for i, row in enumerate(rows)}, torch.from_numpy(weights).to(device))
    # Saved for compare_bootstrap.py: "<task>/<ratio>" -> [N] macro AUROC, "<task>/<ratio>/classes" -> [N, C],
    # "<task>/test_rows" -> the test records (two runs are only paired if these match).
    replicates: Dict[str, np.ndarray] = {}

    headline = "all" if args.all_labels else "clean"
    results: Dict[str, Dict] = {}
    for task in args.tasks:
        spec = specs[task]
        position, x_all = feats[spec["dataset"]]

        def split_data(frame: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, int, np.ndarray]:
            rows = spec["row"](frame)
            found = rows.notna().to_numpy()
            kept = rows[found].to_numpy(dtype=np.int64)
            index = [position[int(r)] for r in kept]
            x = x_all[index]
            y = torch.from_numpy(frame.loc[found, spec["classes"]].to_numpy(dtype=np.float32))
            return x, y, int((~found).sum()), kept

        val_x, val_y, val_missing, _ = split_data(spec["frames"]["val"])
        test_x, test_y, test_missing, test_rows = split_data(spec["frames"]["test"])
        positives = test_y.sum(dim=0).numpy().astype(int)
        valid = (positives > 0) & (positives < len(test_y))             # the classes macro_auc averages
        kept = valid & (positives >= args.min_test_positives)           # ... and those with enough test support
        prevalence = positives / max(len(test_y), 1) * 100
        results[task] = {"classes": len(spec["classes"]), "missing": {"val": val_missing, "test": test_missing},
                         "test_records": len(test_y), "test_positives": dict(zip(spec["classes"], map(int, positives))),
                         "min_test_positives": args.min_test_positives, "dropped_labels": [],   # kept: the result format
                         "excluded": [name for name, keep in zip(spec["classes"], kept) if not keep]}
        if args.bootstrap:
            union, weights = resamples[spec["dataset"]]
            task_weights = weights[:, [union[int(r)] for r in test_rows]]  # [N, n_test]
            replicates[f"{task}/test_rows"], replicates[f"{task}/test_positives"] = test_rows, positives
        for ratio in args.ratios:
            train_frame = spec["frames"]["train"]
            if ratio != 100:   # MERL's own draw
                train_frame, _ = train_test_split(train_frame, train_size=ratio / 100, random_state=42)
            train_x, train_y, train_missing, _ = split_data(train_frame)
            runs = [probe((train_x, train_y), (val_x, val_y), (test_x, test_y), device, args.epochs, seed, args.recipe)
                    for seed in args.seeds]
            summary = {key: (float(np.mean([r[key] for r in runs])), float(np.std([r[key] for r in runs])))
                       for key in ("test_at_best_val", "max_test", "best_val")}
            by_seed = {"auroc": np.array([r["per_class"] for r in runs], dtype=np.float64),          # [seeds, C]
                       "auprc": np.array([r["per_class_auprc"] for r in runs], dtype=np.float64)}
            over_seeds = lambda values: (float(np.mean(values)), float(np.std(values)))
            named = lambda values: {name: (None if np.isnan(v) else float(v)) for name, v in zip(spec["classes"], values)}
            cell = {**summary, "n_train": len(train_y), "train_missing": train_missing,
                    "auprc": over_seeds(by_seed["auprc"][:, valid].mean(axis=1)), "auprc_chance": float(prevalence[valid].mean()),
                    "clean": {"labels": int(kept.sum()), "auprc_chance": float(prevalence[kept].mean()) if kept.any() else None,
                              **{m: (over_seeds(by_seed[m][:, kept].mean(axis=1)) if kept.any() else None) for m in METRICS}},
                    "per_class": named(by_seed["auroc"].mean(axis=0)), "per_class_auprc": named(by_seed["auprc"].mean(axis=0))}
            if args.bootstrap:
                # Per resample: each probe seed's score per class, averaged over seeds; macros average the classes present.
                truth = test_y.to(device)
                for metric, weighted in (("auroc", weighted_auc), ("auprc", weighted_ap)):
                    classes = torch.stack([weighted(truth, torch.from_numpy(r["scores"]).to(device), task_weights)
                                           for r in runs]).mean(dim=0).cpu().numpy()                  # [N, C], NaN = absent
                    replicates[f"{task}/{ratio}/{REPLICATE_KEY[metric]}"] = classes.astype(np.float32)
                    cell["per_class_ci95" if metric == "auroc" else "per_class_auprc_ci95"] = {
                        name: (interval(classes[:, c]) if valid[c] else None) for c, name in enumerate(spec["classes"])}
                    cell["ci95" if metric == "auroc" else "auprc_ci95"] = interval(macro_replicates(classes, valid))
                    cell["clean"][f"{metric}_ci95"] = interval(macro_replicates(classes, kept)) if kept.any() else None
                replicates[f"{task}/{ratio}"] = macro_replicates(replicates[f"{task}/{ratio}/classes"], valid)
            results[task][f"{ratio}%"] = cell
            shown = lambda metric: "{:6.2f}{}".format(
                cell_value(cell, metric, headline)[0],
                " [{:.2f}, {:.2f}]".format(*cell_value(cell, metric, headline)[1]) if args.bootstrap else "")
            print(f"{task:13s} {ratio:3d}% | n_train {len(train_y):5d} | AUROC {shown('auroc')} | AUPRC {shown('auprc')} "
                  f"| max-test (MERL/D-BETA protocol) {summary['max_test'][0]:6.2f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    payload = {"tag": args.tag, "encoder": kind, "checkpoint": args.checkpoint or args.image_checkpoint,
               "epochs": args.epochs, "seeds": args.seeds, "cpsc_first_5s": not args.cpsc_full, "headline_labels": headline,
               "layout": args.layout, "cpsc_pad": "repeat", "recipe": args.recipe, "statement_scores": args.statement_scores,
               "statement_branch": getattr(args, "statement_branch", "context"),
               "results": results}
    if getattr(args, "test_noise", None):   # recorded only when used, so clean runs keep their exact file
        payload["test_noise"] = {"kind": args.test_noise, "snr_db": args.test_snr}
    cells = [(t, r) for t in args.tasks for r in args.ratios]
    groups = {"all": cells, **{f"{r}%": [c for c in cells if c[1] == r] for r in args.ratios},
              **{t: [c for c in cells if c[0] == t] for t in args.tasks}}
    value = lambda t, r, metric, labels: cell_value(results[t][f"{r}%"], metric, labels)[0]
    means = {}
    for metric in METRICS:
        for labels in LABEL_SETS:
            means[f"{metric}_{labels}"] = {}
            for name, members in groups.items():
                entry = {"value": float(np.mean([value(t, r, metric, labels) for t, r in members]))}
                if args.bootstrap:  # the cells' replicates averaged resample by resample
                    keep = lambda t: results_mask(results[t], labels)
                    entry["ci95"] = interval(np.mean([macro_replicates(replicates[f"{t}/{r}/{REPLICATE_KEY[metric]}"], keep(t))
                                                      for t, r in members], axis=0))
                means[f"{metric}_{labels}"][name] = entry
    payload["means"] = means
    if args.bootstrap:
        payload["bootstrap"] = {"resamples": args.bootstrap, "seed": BOOTSTRAP_SEED, "level": 0.95, "means": means["auroc_all"]}
        np.savez_compressed(os.path.join(args.out_dir, f"{args.tag}_bootstrap.npz"), **replicates)
    table = write_report(payload, args.out_dir)
    print("\n" + table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Linear probing on the MERL / D-BETA benchmark")
    parser.add_argument("--checkpoint", default=None, help="signal PhysioJEPA checkpoint")
    parser.add_argument("--image-checkpoint", default=None, help="ImageJEPA checkpoint (probed on the stored kit pages)")
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS), choices=list(TASKS), help="default: the 18 MERL / D-BETA cells")
    parser.add_argument("--ratios", nargs="+", type=int, default=list(RATIOS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="probe seeds (the 1%%/10%% draw stays MERL's)")
    parser.add_argument("--statement-scores", default="off", choices=["off", "concat", "only"],
                        help="add the teacher's 187 statement logits to the probe features (concat) or probe them alone "
                             "(only); --checkpoint or --image-checkpoint")
    parser.add_argument("--statement-branch", default="context", choices=["context", "target"],
                        help="signal statement scores: the head on the context encoder (default, as trained) or on the "
                             "EMA target encoder, so the statement row runs one encoder (2026-11-23)")
    parser.add_argument("--recipe", default="ours", choices=list(RECIPES),
                        help="ours = the protocol; merl_code / dbeta_table10 = the published probes (RECIPES), only to "
                             "explain the published numbers; they set their own epochs")
    parser.add_argument("--bootstrap", type=int, default=1000, metavar="N",
                        help="test-set resamples for the 95%% intervals (0 = none)")
    parser.add_argument("--min-test-positives", type=int, default=10, metavar="N",
                        help="a label needs this many positive test records to count as well supported (default 10)")
    parser.add_argument("--features", default=None, metavar="FILE",
                        help="probe the features saved in this .npz instead of encoding (benchmarks/baselines/*_features.py)")
    parser.add_argument("--all-labels", action="store_true",
                        help="headline = macro over every label, as the literature reports (default: only the well-supported labels)")
    parser.add_argument("--layout", default="kitrgb", choices=list(KIT_LAYOUTS),
                        help="image encoders only: which stored ECG-Image-Kit pages (benchmarks/kit_images.py): kitrgb = "
                             "ECG-Scan-style, wrinkles / rotation, noise and colour on random halves (the headline); "
                             "kitrgb_clean = the same pages undegraded")
    parser.add_argument("--cpsc-full", action="store_true", help="use all 10 s of CPSC2018 instead of MERL's first 5 s")
    parser.add_argument("--test-noise", default=None, choices=list(nstdb.KINDS),
                        help="add real MIT-BIH NSTDB noise to the test records only (bw baseline wander, em electrode "
                             "motion, ma muscle artifact); needs NSTDB_ROOT")
    parser.add_argument("--test-snr", type=float, default=6.0, help="SNR in dB for --test-noise (default 6)")
    parser.add_argument("--signals-root", default=None, metavar="DIR",
                        help="digitized pages (2026-11-25): read <DIR>/<dataset>/signals.npy (cache rows, mV, 0 where the "
                             "page shows nothing) instead of the cache; benchmarks/digitize/")
    parser.add_argument("--page-windows", action="store_true",
                        help="a perfect digitizer (2026-11-25): keep only what the 3 x 4 + lead II kit page prints of each "
                             "lead (II all 10 s, the others 2.5 s), zero elsewhere")
    parser.add_argument("--observed-only", action="store_true",
                        help="with --signals-root / --page-windows (2026-11-28): centre each lead and scale the record over "
                             "the observed samples instead of over the zero-filled record (benchmarks/observed_input.py)")
    parser.add_argument("--batch-size", type=int, default=128, help="feature extraction batch")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="loader workers (stored pages are decoded in them)")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", default="benchmarks/results")
    args = parser.parse_args()
    if args.statement_scores != "off" and args.features:
        parser.error("--statement-scores needs --checkpoint or --image-checkpoint")
    if args.statement_branch != "context" and not (args.checkpoint and args.statement_scores != "off"):
        parser.error("--statement-branch target needs a signal --checkpoint and --statement-scores")
    if args.recipe != "ours":
        args.epochs = RECIPES[args.recipe]["epochs"]
    if args.test_noise and args.features:
        parser.error("--test-noise needs an encoder (--checkpoint): saved features are already encoded")
    if args.features:
        stored = dict(np.load(args.features))
        cache_ids, specs = load_specs(args.tasks)
        feats = {d: ({int(r): i for i, r in enumerate(stored[f"{d}/rows"])}, torch.from_numpy(stored[f"{d}/x"].astype(np.float32)))
                 for d in {spec["dataset"] for spec in specs.values()}}
        print(f"Features: {args.features} ({stored['kind']})")
        evaluate(args, str(stored["kind"]), cache_ids, specs, feats, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        return
    if bool(args.checkpoint) == bool(args.image_checkpoint):
        parser.error("give exactly one of --checkpoint, --image-checkpoint (or --features)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform, embed, kind = build_encoder(args, device)
    print(f"Encoder: {kind}")

    if "cpsc2018" in args.tasks and not args.cpsc_full and args.image_checkpoint:
        print("WARNING: the kit pages hold CPSC2018 at 10 s only; use --cpsc-full (ECG-Scan brings every signal to 10 s).",
              flush=True)
    cache_ids, specs = load_specs(args.tasks)
    if (args.signals_root or args.page_windows) and (getattr(transform, "drawing", None) or not args.cpsc_full):
        raise SystemExit("--signals-root / --page-windows: signal encoders, --cpsc-full (the pages hold CPSC2018 at 10 s)")
    if args.test_noise and (getattr(transform, "drawing", None) or args.signals_root or args.page_windows):
        raise SystemExit("--test-noise: signal encoders on the recorded signal only (pages are read from stored drawings)")
    if args.observed_only and not (args.checkpoint and args.cpsc_full):
        raise SystemExit("--observed-only: our signal encoder (--checkpoint) with --cpsc-full")
    feats = encode_records(specs, transform, embed, device, args.batch_size, args.workers, args.cpsc_full,
                           signals_root=args.signals_root, page_windows=args.page_windows,
                           test_noise=(args.test_noise, args.test_snr) if args.test_noise else None)
    evaluate(args, kind, cache_ids, specs, feats, device)


if __name__ == "__main__":
    main()
