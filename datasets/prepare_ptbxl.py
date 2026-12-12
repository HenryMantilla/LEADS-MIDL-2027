"""One-off: build the PTB-XL index JSON and the float16 waveform memmap."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from datasets import build_cache, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PTB-XL index and waveform cache")
    parser.add_argument("--root", default=None, help="PTB-XL 1.0.3 directory")
    parser.add_argument("--index", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-cache", action="store_true", help="index only")
    args = parser.parse_args()

    cfg = get_config("ptbxl")
    root = args.root or cfg.data.root
    index = args.index or cfg.data.index_json
    cache_dir = args.cache_dir or cfg.data.cache_dir

    build_index(root, index)
    if not args.no_cache:
        path = build_cache(index, cache_dir, cfg.data.num_leads, cfg.data.signal_length)
        print(f"\nWaveform cache: {path}")


if __name__ == "__main__":
    main()