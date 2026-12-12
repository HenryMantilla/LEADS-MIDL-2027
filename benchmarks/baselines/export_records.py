"""Write benchmarks/features/baselines/records.npz: the records every task uses and what is kept of each (our venv).

The same records and cuts as ``merl_linear_probe.encode_records``: per dataset, every cache row in any split of any
of the six tasks; CPSC2018 keeps its first 5 s (``keep``) or 10 s with shorter records repeated (``keep_full``).
Then checks that ``protocol.batches`` gives exactly the arrays of ``merl_linear_probe.CacheRows``.

    .venv/bin/python benchmarks/baselines/export_records.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import merl_linear_probe as bench
import protocol


def main() -> None:
    if os.path.exists(protocol.RECORDS) and "--check-only" in sys.argv:
        check()
        return
    _, specs = bench.load_specs(list(bench.DEFAULT_TASKS))
    arrays = {}
    for dataset in protocol.DATASETS:
        rows = np.array(sorted({int(r) for spec in specs.values() if spec["dataset"] == dataset
                                for frame in spec["frames"].values() for r in spec["row"](frame).dropna()}), dtype=np.int64)
        lengths = bench.record_lengths(dataset, rows)
        full = lengths if lengths is not None else np.full(len(rows), protocol.LENGTH, dtype=np.int64)
        arrays[f"{dataset}/rows"] = rows
        arrays[f"{dataset}/keep"] = np.full(len(rows), 2500, dtype=np.int64) if dataset == "cpsc2018" else full
        arrays[f"{dataset}/keep_full"] = full
        print(f"{dataset}: {len(rows):,} records", flush=True)
    os.makedirs(protocol.OUT_DIR, exist_ok=True)
    np.savez(protocol.RECORDS, **arrays)
    check()


def check() -> None:
    """The first and a spread of 50 records equal CacheRows' output, both CPSC2018 cuts (reads ~300 records)."""
    for dataset in protocol.DATASETS:
        for full in (False, True):
            rows, keep = protocol.records(full)[dataset]
            first = None if (dataset != "cpsc2018" or full) else 2500
            lengths = None if first else bench.record_lengths(dataset, rows)
            reference = bench.CacheRows(f"cache/{dataset}/signals.npy", rows, first, lambda x: x, lengths=lengths)
            pick = np.unique(np.r_[0, np.linspace(0, len(rows) - 1, 50).astype(int)])
            got = [x for _, b in protocol.batches(dataset, 64, full, positions=pick) for x in b]   # ~51 records only
            for i, x in zip(pick, got):
                if not np.array_equal(x, reference[i]):
                    raise SystemExit(f"protocol.batches differs from CacheRows: {dataset} row {rows[i]} (full={full})")
    print(f"-> {protocol.RECORDS} (checked against merl_linear_probe.CacheRows)")


if __name__ == "__main__":
    main()
