"""ECG-Image-Kit pages of MIMIC-IV-ECG records, paired with their signals (image student pretraining).

The pages are drawn once by ``benchmarks/kit_images.py training`` into an image cache (``cache/kit_rgb``): lossy
colour WebP bytes concatenated in ``images.bin``, ``image_index.npy`` (``int64 [N, 2]``: offset, length) keyed by
MIMIC cache row, ``image_status.npy`` (1 = stored) and ``images.json`` (size, format). Decoding costs well under a
millisecond per page in the loader workers. Signals always come from the MIMIC waveform cache.
"""

from __future__ import annotations

import io
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import common, mimic

IMAGES_FILE, INDEX_FILE, STATUS_FILE, META_FILE = "images.bin", "image_index.npy", "image_status.npy", "images.json"
OK = 1   # image_status.npy: the page is stored


def decode_image(data, colour: bool = False) -> np.ndarray:
    """Stored bytes -> uint8 ``[H, W]``, or ``[H, W, 3]`` with ``colour`` (the kit pages of benchmarks/kit_images.py).
    WebP has no gray mode, so the cache says which it holds (``is_colour``), not the file."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB" if colour else "L"), dtype=np.uint8)


def is_colour(image_cache_dir: str) -> bool:
    """Whether an image cache holds colour pages (its images.json format ends in "-RGB")."""
    with open(os.path.join(image_cache_dir, META_FILE), "r", encoding="utf-8") as handle:
        return json.load(handle).get("format", "").endswith("-RGB")


def paired_rows(image_cache_dir: str) -> np.ndarray:
    """MIMIC cache rows that have a stored image."""
    status_path = os.path.join(image_cache_dir, STATUS_FILE)
    meta_path = os.path.join(image_cache_dir, META_FILE)
    if not (os.path.exists(status_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(
            f"No finished image cache in '{image_cache_dir}'. Draw it with benchmarks/kit_images.py training."
        )
    return np.flatnonzero(np.load(status_path, mmap_mode="r") == OK)


# -------------------------------------------------------------------- dataset
class PairedECGImageDataset(Dataset):
    """Yields ``(signal [12, L] float16 raw, image [H, W] (or [H, W, 3] colour) uint8)``.

    Signals are raw (normalise on device with ``common.to_device``) and images
    are raw uint8 (``ImageJEPA`` scales them on device), so the workers only
    copy bytes and decode WebP. Holds numpy arrays only (see ``common.ECGDataset``).
    """

    def __init__(self, rows: np.ndarray, signal_cache: str, image_cache_dir: str) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.signal_cache, self.image_cache_dir = signal_cache, image_cache_dir
        self.colour = is_colour(image_cache_dir)
        self._signals = self._blob = self._index = None

    def __getstate__(self) -> Dict:
        return {**self.__dict__, "_signals": None, "_blob": None, "_index": None}

    def __len__(self) -> int:
        return len(self.rows)

    def _open(self) -> None:
        if self._signals is None:
            self._signals = np.load(self.signal_cache, mmap_mode="r")
            self._blob = np.memmap(os.path.join(self.image_cache_dir, IMAGES_FILE), dtype=np.uint8, mode="r")
            self._index = np.load(os.path.join(self.image_cache_dir, INDEX_FILE), mmap_mode="r")

    def __getitems__(self, indices: Sequence[int]) -> List[Tuple[torch.Tensor, ...]]:
        self._open()
        rows = self.rows[np.asarray(indices, dtype=np.int64)]
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]

        def read(array):
            out = np.empty((len(rows), *array.shape[1:]), dtype=array.dtype)
            out[order] = array[sorted_rows]
            return torch.from_numpy(out)

        signals = read(self._signals)
        spans = self._index[rows]
        images = torch.from_numpy(np.stack([decode_image(self._blob[o : o + n], self.colour) for o, n in spans]))
        return list(zip(signals, images))

    def __getitem__(self, idx: int):
        return self.__getitems__([idx])[0]


def get_dataloaders(cfg) -> Tuple[DataLoader, DataLoader]:
    """Patient-level train/val over the paired studies (the MIMIC split, filtered to rows with an image)."""
    train_rec, val_rec = mimic.get_splits(
        cfg.data.index_json,
        cfg.data.root,
        val_frac=cfg.data.val_frac,
        subset_frac=cfg.data.subset_frac,
        seed=cfg.data.split_seed,
        exclude=common.cache_failures(cfg.data.cache_dir),
    )
    paired = set(paired_rows(cfg.data.image_cache_dir).tolist())
    with open(os.path.join(cfg.data.image_cache_dir, META_FILE), "r", encoding="utf-8") as handle:
        stored = json.load(handle)
    if (stored["height"], stored["width"]) != (cfg.data.image_height, cfg.data.image_width):
        raise ValueError(
            f"'{cfg.data.image_cache_dir}' holds {stored['height']}x{stored['width']} images, but the config asks for "
            f"{cfg.data.image_height}x{cfg.data.image_width}. Pass the matching --image-cache-dir or rebuild the cache."
        )
    signal_cache = common.cache_path(cfg.data.cache_dir)
    if signal_cache is None:
        raise FileNotFoundError(f"No MIMIC waveform cache in '{cfg.data.cache_dir}'. Run `python -m datasets.prepare_mimic`.")

    rows_of = lambda records: np.sort(np.array([r["cache_index"] for r in records if r["cache_index"] in paired], dtype=np.int64))
    train_rows, val_rows = rows_of(train_rec), rows_of(val_rec)

    def loader(rows, batch_size, shuffle):
        return common.make_loader(PairedECGImageDataset(rows, signal_cache, cfg.data.image_cache_dir), cfg, batch_size, shuffle)

    train = loader(train_rows, cfg.data.batch_size, True)
    val = loader(val_rows, cfg.data.batch_size * 2, False)
    print(f"Image-signal pairs: train {len(train_rows):,} | val {len(val_rows):,}")
    return train, val
