#!/usr/bin/env bash
# MERL's benchmark splits (Liu et al., ICML 2024; github.com/cheliu-computation/MERL-ICML2024, finetune/data_split),
# used unchanged by every probe. Downloads the 18 CSVs and checks each against benchmarks/merl_splits/SHA256SUMS.
set -euo pipefail
URL=https://raw.githubusercontent.com/cheliu-computation/MERL-ICML2024/main/finetune/data_split
DEST=${DEST:-benchmarks/merl_splits}
while read -r sum path; do
  rel=${path#benchmarks/merl_splits/}; mkdir -p "$DEST/$(dirname "$rel")"
  curl -fsSL "$URL/$rel" -o "$DEST/$rel"
  [[ $(sha256sum "$DEST/$rel" | cut -d' ' -f1) == "$sum" ]] || { echo "checksum mismatch: $rel"; exit 1; }
  echo "ok $rel"
done < benchmarks/merl_splits/SHA256SUMS
