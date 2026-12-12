"""One-off: build the CPSC2018 index JSON and the float16 waveform memmap.

Indexes and caches both the core ``cpsc_2018`` set and (unless ``--no-extra``)
``cpsc_2018_extra`` -- ``cfg.data.use_extra`` then controls at load time
whether the extra records actually join training, with no need to rebuild
anything to flip that choice. Pass ``--no-extra`` only if you don't want the
extra waveforms indexed/cached at all (e.g. to save disk).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from datasets import cpsc2018


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CPSC2018 index and waveform cache")
    parser.add_argument(
        "--root", default=None,
        help="Directory containing 'cpsc_2018/' (and optionally 'cpsc_2018_extra/')",
    )
    parser.add_argument("--index", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-cache", action="store_true", help="index only")
    parser.add_argument(
        "--no-extra", action="store_true",
        help="Skip cpsc_2018_extra entirely at index/cache time (not just at load time).",
    )
    parser.add_argument("--seed", type=int, default=42, help="seed for the frozen 70/10/20 split")
    args = parser.parse_args()

    cfg = get_config("cpsc2018")
    root = args.root or cfg.data.root
    index = args.index or cfg.data.index_json
    cache_dir = args.cache_dir or cfg.data.cache_dir

    cpsc2018.build_index(root, index, seed=args.seed, include_extra=not args.no_extra)
    if not args.no_cache:
        path = cpsc2018.build_cache(index, cache_dir, cfg.data.num_leads, cfg.data.signal_length)
        print(f"\nWaveform cache: {path}")


if __name__ == "__main__":
    main()
