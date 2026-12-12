#!/usr/bin/env bash
# Parameters and GFLOPs per encoder (tab:compute): ours here; each baseline with its own environment, e.g.
#   third_party/baselines/dbeta/venv/bin/python benchmarks/baselines/flops.py dbeta
set -euo pipefail; source scripts/env.sh
for m in ours_signal ours_signal_stmt_ema ours_image ours_image_stmt; do $PY benchmarks/baselines/flops.py "$m"; done
