"""Dataset-agnostic pipeline shared by every dataset module.

Each dataset module (``ptbxl``, ``csn``, ``cpsc2018``, ``mimic``) only knows
how to index its own directory layout and split its records. Everything
downstream of a list of record dicts lives here:

* **Index I/O** -- ``load_index`` builds on first use, reads JSON afterwards.
* **Waveform cache** -- one float16 memmap ``[N, leads, samples]``, filled in
  parallel. Records that fail to decode are zero-filled *and* listed in the
  cache metadata, so loaders can drop them instead of training on flat lines.
* **ECGDataset** -- holds only numpy arrays (cache rows, labels, and paths
  when uncached), never the per-record dicts. Python objects shared with
  forked DataLoader workers get their refcounts touched on every access,
  which silently copies them into every worker (pytorch/pytorch#13246); at
  MIMIC scale (~800k records) that is gigabytes per worker.
* **Batched reads** -- ``__getitems__`` reads a whole batch from the memmap in
  one sorted fancy-index call and normalises it vectorised, instead of
  ``batch_size`` separate Python-level reads. Outputs are bit-identical to the
  per-sample path.
* **Device-side normalisation** -- the robust median scaling is ~95% of the
  loader's CPU cost. Pretraining loaders can skip it (``normalize_on_device``)
  and ship raw float16 rows; the training loop then calls ``to_device``,
  which reproduces ``normalize`` bit-for-bit on the GPU.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from constants import LEAD_ORDER

CACHE_FILE, CACHE_META = "signals.npy", "signals.json"
_CACHE_CHUNK = 256  # records per worker task when building the cache


# --------------------------------------------------------------------- index
def load_index(index_json: str, root: Optional[str], build: Callable[[str, str], Dict]) -> Dict:
    """Read ``index_json``, building it from ``root`` with ``build`` if missing."""
    if not os.path.exists(index_json):
        if root is None:
            raise FileNotFoundError(f"'{index_json}' not found and no root given to build it.")
        return build(root, index_json)
    with open(index_json, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_records(index_json: str, root: Optional[str], build: Callable[[str, str], Dict]) -> Tuple[Dict, List[Dict]]:
    """Load the index and tag each record with its row in the waveform cache."""
    payload = load_index(index_json, root, build)
    records = payload["records"]
    for position, record in enumerate(records):
        record.setdefault("cache_index", position)
    return payload, records


def write_index(payload: Dict, output_json: str, indent: Optional[int] = 2) -> None:
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent)


# -------------------------------------------------------------------- labels
def encode_labels(records: Sequence[Dict], classes: Sequence[str], label_key: str) -> np.ndarray:
    """Multi-hot ``[N, C]`` float32 matrix; codes outside ``classes`` are ignored."""
    lookup = {name: i for i, name in enumerate(classes)}
    labels = np.zeros((len(records), len(classes)), dtype=np.float32)
    for row, record in enumerate(records):
        for code in record.get(label_key, []):
            column = lookup.get(code)
            if column is not None:
                labels[row, column] = 1.0
    return labels


# ------------------------------------------------------------------ waveforms
def lead_permutation(sig_names: Sequence[str]) -> List[int]:
    """Channel indices that put a record's leads in ``LEAD_ORDER``.

    Datasets disagree on storage order: MIMIC-IV-ECG writes aVF before aVL,
    everything else follows ``LEAD_ORDER``. Matching is case-insensitive
    (PTB-XL spells ``AVR``). A record missing any lead is an error rather
    than a silently shifted channel.
    """
    position = {name.strip().upper(): i for i, name in enumerate(sig_names)}
    missing = [lead for lead in LEAD_ORDER if lead.upper() not in position]
    if missing:
        raise ValueError(f"record lacks lead(s) {missing}; has {list(sig_names)}")
    return [position[lead.upper()] for lead in LEAD_ORDER]


def read_wfdb(record_path: str, num_leads: int, signal_length: int) -> np.ndarray:
    """One record as float32 ``[num_leads, signal_length]`` in ``LEAD_ORDER``, zero-padded or truncated."""
    import wfdb  # local import: only needed on the uncached path and when caching

    signal, fields = wfdb.rdsamp(record_path)
    signal = signal[:, lead_permutation(fields["sig_name"])]
    signal = np.nan_to_num(signal.T.astype(np.float32), nan=0.0)
    out = np.zeros((num_leads, signal_length), dtype=np.float32)
    length = min(signal.shape[-1], signal_length)
    out[:, :length] = signal[:num_leads, :length]
    return out


def _cache_chunk(
    array_path: str, start: int, paths: Sequence[str], num_leads: int, signal_length: int, skip_errors: bool
) -> List[int]:
    """Worker: decode ``paths`` into cache rows ``start..``; return rows that failed."""
    memmap = np.load(array_path, mmap_mode="r+")
    failed = []
    for offset, path in enumerate(paths):
        try:
            memmap[start + offset] = read_wfdb(path, num_leads, signal_length).astype(np.float16)
        except Exception as exc:
            if not skip_errors:
                raise
            print(f"  [warn] skipping record {path}: {exc}")
            failed.append(start + offset)
    memmap.flush()
    return failed


def build_cache(
    records: Sequence[Dict],
    cache_dir: str,
    num_leads: int = 12,
    signal_length: int = 5000,
    skip_errors: bool = False,
    workers: Optional[int] = None,
) -> str:
    """Materialise all waveforms into one float16 memmap, decoding in parallel. Idempotent.

    Row ``i`` holds ``records[i]``. With ``skip_errors`` a record that fails to
    decode leaves a zero row and is listed under ``"failed"`` in the metadata
    (see ``cache_failures``); otherwise the first failure aborts the build.
    """
    os.makedirs(cache_dir, exist_ok=True)
    array_path = os.path.join(cache_dir, CACHE_FILE)
    meta_path = os.path.join(cache_dir, CACHE_META)
    shape = [len(records), num_leads, signal_length]

    if os.path.exists(array_path) and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("shape") == shape and meta.get("lead_order") == list(LEAD_ORDER):
            print(f"-> Cache already present: {array_path}")
            return array_path

    # Create the file (zero-filled, so failed rows are well defined), then let
    # workers reopen it r+ and write disjoint row ranges.
    np.lib.format.open_memmap(array_path, mode="w+", dtype=np.float16, shape=tuple(shape)).flush()

    paths = [record["record_path"] for record in records]
    failed: List[int] = []
    workers = workers or min(os.cpu_count() or 1, 16)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for start in range(0, len(paths), _CACHE_CHUNK):
            chunk = paths[start : start + _CACHE_CHUNK]
            future = pool.submit(_cache_chunk, array_path, start, chunk, num_leads, signal_length, skip_errors)
            futures[future] = len(chunk)
        with tqdm(total=len(paths), desc="Caching waveforms") as progress:
            for future in as_completed(futures):
                failed.extend(future.result())
                progress.update(futures[future])

    meta = {"num_records": len(records), "shape": shape, "lead_order": list(LEAD_ORDER), "failed": sorted(failed)}
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle)
    if failed:
        print(f"-> {len(failed)} record(s) failed to decode; loaders will skip them.")
    return array_path


def cache_path(cache_dir: Optional[str]) -> Optional[str]:
    """The cache file under ``cache_dir`` if it has been built, else ``None``."""
    if not cache_dir:
        return None
    candidate = os.path.join(cache_dir, CACHE_FILE)
    if not os.path.exists(candidate):
        return None
    meta_path = os.path.join(cache_dir, CACHE_META)
    lead_order = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as handle:
            lead_order = json.load(handle).get("lead_order")
    if lead_order != list(LEAD_ORDER):
        # Caches built before leads were reordered hold each dataset's storage
        # order (MIMIC: aVF before aVL). Refuse rather than train on it.
        raise RuntimeError(
            f"'{candidate}' was built without lead reordering (lead_order={lead_order}). "
            f"Delete {cache_dir}/ and rerun the dataset's prepare script."
        )
    return candidate


def cache_failures(cache_dir: Optional[str]) -> frozenset:
    """Cache rows that failed to decode (empty if there is no cache)."""
    meta_path = os.path.join(cache_dir, CACHE_META) if cache_dir else ""
    if not os.path.exists(meta_path):
        return frozenset()
    with open(meta_path, "r", encoding="utf-8") as handle:
        return frozenset(json.load(handle).get("failed", ()))


def drop_failed(records: Sequence[Dict], failed: Collection[int]) -> List[Dict]:
    if not failed:
        return list(records)
    kept = [r for r in records if r["cache_index"] not in failed]
    if len(kept) < len(records):
        print(f"-> Dropped {len(records) - len(kept)} record(s) that failed to cache.")
    return kept


# -------------------------------------------------------------- normalisation
def normalize(signals: np.ndarray, mode: str) -> np.ndarray:
    """Normalise a ``[..., leads, samples]`` float32 array: ``"center"`` removes each lead's DC offset (a genuine
    electrode artefact) and keeps millivolts; the kors_amp embedding scales the record itself."""
    if mode != "center":
        raise ValueError(f"unknown normalisation {mode!r} (only 'center')")
    return signals - np.median(signals, axis=-1, keepdims=True)


def _median(x: torch.Tensor, dim) -> torch.Tensor:
    """``np.median`` semantics (mean of the two middle values for even counts), keepdim."""
    if isinstance(dim, tuple):  # trailing dims only: flatten them into one
        flat = x.reshape(*x.shape[: x.dim() - len(dim)], -1)
        return _median(flat, -1).reshape(*flat.shape[:-1], *([1] * len(dim)))
    n = x.shape[dim]
    ordered = x.sort(dim=dim).values
    upper = ordered.narrow(dim, n // 2, 1)
    return upper if n % 2 else (ordered.narrow(dim, n // 2 - 1, 1) + upper) / 2


def normalize_torch(signals: torch.Tensor, mode: str) -> torch.Tensor:
    """``normalize`` for float32 tensors on any device; same arithmetic, same results."""
    if mode != "center":
        raise ValueError(f"unknown normalisation {mode!r} (only 'center')")
    return signals - _median(signals, -1)


def to_device(signals: torch.Tensor, device: torch.device, mode: str) -> torch.Tensor:
    """Move a batch from a ``normalize_on_device`` loader to ``device`` and normalise it there."""
    return normalize_torch(signals.to(device, non_blocking=True).float(), mode)


# -------------------------------------------------------------------- dataset
class ECGDataset(Dataset):
    """Multi-label 12-lead ECG dataset over the memmap cache (or raw WFDB as a fallback).

    Yields ``(signal [leads, samples], labels [C])``. For label-free corpora
    pass ``labels=None``: the label tensor is then empty (``C == 0``).

    With ``normalize_on_device`` signals come out raw (float16 from the
    cache) and the consumer must pass them through ``to_device``.
    """

    def __init__(
        self,
        records: Sequence[Dict],
        labels: Optional[np.ndarray] = None,
        normalize_mode: str = "center",
        signal_length: int = 5000,
        num_leads: int = 12,
        cache_file: Optional[str] = None,
        normalize_on_device: bool = False,
    ) -> None:
        self.labels = labels if labels is not None else np.zeros((len(records), 0), dtype=np.float32)
        if len(self.labels) != len(records):
            raise ValueError("labels must have one row per record.")
        self.normalize_mode = normalize_mode
        self.signal_length = signal_length
        self.num_leads = num_leads
        self.cache_file = cache_file
        self.normalize_on_device = normalize_on_device
        if cache_file is not None:
            self.rows = np.fromiter((r["cache_index"] for r in records), dtype=np.int64, count=len(records))
            self.paths = None
        else:
            self.rows = None
            self.paths = np.array([r["record_path"] for r in records])
        self._memmap: Optional[np.ndarray] = None  # opened lazily, once per worker

    def __getstate__(self) -> Dict:
        # Never ship an open memmap to a worker: under the "spawn" start method
        # it would be pickled as a full in-memory copy of the cache.
        return {**self.__dict__, "_memmap": None}

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def num_classes(self) -> int:
        return self.labels.shape[1]

    def _read(self, indices: np.ndarray) -> np.ndarray:
        if self.cache_file is None:
            return np.stack([read_wfdb(str(self.paths[i]), self.num_leads, self.signal_length) for i in indices])
        if self._memmap is None:
            self._memmap = np.load(self.cache_file, mmap_mode="r")
        # Sorted rows turn a batch of random reads into one forward sweep over
        # the file; scatter back afterwards so the sampler's order is kept.
        rows = self.rows[indices]
        order = np.argsort(rows, kind="stable")
        dtype = self._memmap.dtype if self.normalize_on_device else np.float32
        out = np.empty((len(rows), *self._memmap.shape[1:]), dtype=dtype)
        out[order] = self._memmap[rows[order]]
        return out

    def __getitems__(self, indices: Sequence[int]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        indices = np.asarray(indices, dtype=np.int64)
        signals = self._read(indices)
        if not self.normalize_on_device:
            signals = normalize(signals, self.normalize_mode)
        signals = torch.from_numpy(signals)
        labels = torch.from_numpy(self.labels[indices])
        return list(zip(signals, labels))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.__getitems__([idx])[0]


# -------------------------------------------------------------------- loaders
def build_dataset(
    cfg,
    records: Sequence[Dict],
    classes: Sequence[str],
    label_key: Optional[str],
    normalize_on_device: bool = False,
) -> ECGDataset:
    """``label_key=None`` builds a label-free dataset (pretraining-only corpora)."""
    # A record that failed to decode owns a zero-filled cache row. Feeding that
    # to an encoder is silently wrong -- it is not an ECG -- so drop it here,
    # the one point every loader routes through. No-op on a clean cache, and
    # a safety net for callers that did not pass ``exclude`` to get_splits.
    records = drop_failed(records, cache_failures(cfg.data.cache_dir))
    labels = None if label_key is None else encode_labels(records, classes, label_key)
    return ECGDataset(
        records,
        labels,
        normalize_mode=cfg.data.normalize,
        signal_length=cfg.data.signal_length,
        num_leads=cfg.data.num_leads,
        cache_file=cache_path(cfg.data.cache_dir),
        normalize_on_device=normalize_on_device,
    )


def make_loader(dataset: ECGDataset, cfg, batch_size: int, shuffle: bool, persistent: bool = True, sampler=None) -> DataLoader:
    workers = cfg.data.num_workers
    return DataLoader(
        dataset,
        batch_size=min(batch_size, max(len(dataset), 1)),
        shuffle=shuffle and sampler is None,
        sampler=sampler,   # an order of its own for the training epoch (still ``shuffle=True`` for drop_last)
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,  # keeps batch statistics stable during training
        persistent_workers=persistent and workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def eval_loader(
    cfg, records: Sequence[Dict], classes: Sequence[str], label_key: Optional[str], batch_size: Optional[int] = None
) -> DataLoader:
    """Deterministic, unshuffled loader for feature extraction and probing."""
    dataset = build_dataset(cfg, records, classes, label_key)
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def loaders_from_splits(
    cfg,
    train_rec: Sequence[Dict],
    val_rec: Sequence[Dict],
    test_rec: Sequence[Dict],
    classes: Sequence[str],
    label_key: Optional[str],
    normalize_on_device: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """``(train, val, test, classes)``; evaluation loaders use twice the batch size."""
    eval_batch = cfg.data.batch_size * 2

    def loader(records, batch_size, shuffle):
        dataset = build_dataset(cfg, records, classes, label_key, normalize_on_device)
        return make_loader(dataset, cfg, batch_size, shuffle)

    return (
        loader(train_rec, cfg.data.batch_size, True),
        loader(val_rec, eval_batch, False),
        loader(test_rec, eval_batch, False),
        list(classes),
    )
