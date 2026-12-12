"""One-off: build the CSN (Chapman-Shaoxing) index JSON and the float16 waveform memmap."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from datasets import csn


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSN index and waveform cache")
    parser.add_argument("--root", default=None, help="CSN (ecg-arrhythmia) 1.0.0 directory")
    parser.add_argument("--index", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-cache", action="store_true", help="index only")
    parser.add_argument("--seed", type=int, default=42, help="seed for the frozen 70/10/20 split")
    args = parser.parse_args()

    cfg = get_config("csn")
    root = args.root or cfg.data.root
    index = args.index or cfg.data.index_json
    cache_dir = args.cache_dir or cfg.data.cache_dir

    csn.build_index(root, index, seed=args.seed)
    if not args.no_cache:
        path = csn.build_cache(index, cache_dir, cfg.data.num_leads, cfg.data.signal_length)
        print(f"\nWaveform cache: {path}")


if __name__ == "__main__":
    main()
