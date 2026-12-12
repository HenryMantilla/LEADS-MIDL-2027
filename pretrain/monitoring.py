"""What PhysioJEPA pretraining reports beyond its loss.

A JEPA's loss is a poor guide on its own: it can fall while the features get
worse, and representational collapse makes it look *better*. These helpers
add the signals that actually answer "is this encoder any good":

* ``OnlineProbe`` -- linear probes on the PTB-XL tasks (super, sub, form,
  rhythm; train folds 1-8, scored on val fold 9, never the test fold) over
  the frozen EMA teacher's mean-pooled features. The README ranks encoders by
  probe AUROC, so the run tracks it too, and selects checkpoints on the mean.
  A monitor, not the paper number: that is the MERL / D-BETA benchmark
  (``benchmarks/merl_linear_probe.py``), on the test folds.
* ``effective_rank`` -- exp(entropy) of the normalised singular values of the
  pooled teacher features (max = feature dim). ``target_std`` can stay
  non-zero while the embedding folds onto a few directions; the rank drops.
* ``run_metadata`` -- git commit (+ dirty flag) and dataset sizes, so a wandb
  run is reproducible from its config. (``WaveCosine``, the per-wave validation cosine
  for anatomical masking, was removed with it on 2026-11-18.)
"""

from __future__ import annotations

import subprocess
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import get_config
from datasets import eval_loader, get_splits
from datasets.common import cache_failures, encode_labels


PROBE_TASKS = ("super", "sub", "form", "rhythm")


@torch.no_grad()
def pooled_features(model, loader: DataLoader, device: torch.device, desc: str) -> torch.Tensor:
    """One pass over ``loader`` -> the EMA teacher's mean-pooled tokens ``[N, D]``."""
    model.eval()
    pooled = []
    for batch in tqdm(loader, desc=desc, leave=False):
        features = model.extract_features(batch[0].to(device, non_blocking=True), use_teacher=True)
        pooled.append(features.mean(dim=1).float().cpu())
    return torch.cat(pooled)


def fit_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
) -> float:
    """Fit one linear layer on cached ``[N, D]`` features; return macro AUROC (%) on the test features."""
    # Standardise: probes on frozen features converge far faster this way.
    mean = train_x.float().mean(dim=0, keepdim=True)
    std = train_x.float().std(dim=0, keepdim=True) + 1e-6
    train_x = ((train_x.float() - mean) / std).to(train_x.dtype)
    test_x = ((test_x.float() - mean) / std).to(test_x.dtype)

    head = nn.Linear(train_x.size(-1), train_y.size(1)).to(device)
    optimizer = AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=min(batch_size, len(train_x)), shuffle=True)

    head.train()
    for _ in tqdm(range(epochs), desc="linear probe", leave=False):
        for features, labels in loader:
            loss = criterion(head(features.to(device).float()), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    head.eval()
    with torch.no_grad():
        scores = torch.cat([
            torch.sigmoid(head(test_x[start:start + batch_size].to(device).float())).cpu()
            for start in range(0, len(test_x), batch_size)
        ]).numpy()
    truth = test_y.numpy()
    aucs = [roc_auc_score(truth[:, i], scores[:, i]) for i in range(truth.shape[1]) if len(np.unique(truth[:, i])) > 1]
    return float(np.mean(aucs) * 100.0) if aucs else 0.0


class OnlineProbe:
    """Linear probes on PTB-XL tasks (train folds 1-8, scored on val fold 9).

    Features are extracted **once** per call over every record any task needs
    (the teacher's mean-pooled tokens), then one linear probe is fitted per
    task on that shared cache -- so probing four tasks costs one forward pass
    over PTB-XL, not four. Returns ``probe/ptbxl_<task>_auroc`` per task and
    ``probe/ptbxl_mean_auroc``, their mean, which is what checkpoint selection
    uses: on MIMIC, morphology tasks (super, form) peaked early while rhythm
    kept improving, so selecting on one task hides that trade-off.
    """

    def __init__(self, normalize: str, batch_size: int = 256, epochs: int = 50, num_workers: int = 8,
                 tasks: Sequence[str] = PROBE_TASKS) -> None:
        self.epochs, self.tasks = epochs, list(tasks)
        cfg = get_config("ptbxl", task="super", **{
            "data.normalize": normalize, "data.batch_size": batch_size, "data.num_workers": num_workers,
        })
        exclude = cache_failures(cfg.data.cache_dir)
        by_row: Dict[int, Dict] = {}
        self.splits = {}
        for task in self.tasks:
            task_cfg = get_config("ptbxl", task=task)
            train, val, _, classes = get_splits(task_cfg.data.index_json, task, task_cfg.data.root, dataset="ptbxl", exclude=exclude)
            classes = task_cfg.data.target_classes or classes
            self.splits[task] = {
                name: (np.array([r["cache_index"] for r in records], dtype=np.int64),
                       torch.from_numpy(encode_labels(records, classes, task)))
                for name, records in (("train", train), ("val", val))
            }
            for record in train + val:
                by_row[record["cache_index"]] = record
        records = [by_row[row] for row in sorted(by_row)]
        self.position = {row: i for i, row in enumerate(sorted(by_row))}
        self.loader = eval_loader(cfg, records, [], batch_size)  # no labels needed here

    def __call__(self, model, device: torch.device) -> Dict[str, float]:
        features = pooled_features(model, self.loader, device, "probe features")
        out = {}
        for task, split in self.splits.items():
            (train_rows, train_y), (val_rows, val_y) = split["train"], split["val"]
            take = lambda rows: features[torch.as_tensor([self.position[r] for r in rows])]
            out[f"probe/ptbxl_{task}_auroc"] = fit_linear_probe(take(train_rows), train_y, take(val_rows), val_y, device, epochs=self.epochs)
        out["probe/ptbxl_mean_auroc"] = float(np.mean([out[f"probe/ptbxl_{t}_auroc"] for t in self.tasks]))
        return out


def effective_rank(features: torch.Tensor) -> float:
    """``[N, D]`` -> exp(entropy of normalised singular values), in [1, D]."""
    centered = features.float() - features.float().mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    p = singular / singular.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def run_metadata(cfg, train_loader, val_loader) -> Dict[str, object]:
    meta: Dict[str, object] = {
        "data/n_train": len(train_loader.dataset),
        "data/n_val": len(val_loader.dataset),
        "data/steps_per_epoch": len(train_loader),
    }
    try:
        meta["git/commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        meta["git/dirty"] = bool(dirty.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return meta
