#!/usr/bin/env bash
# ECG-Image-Kit pages (benchmarks/kit_images.py), in the kit's own environment. One seed per record: rerunning gives the
# same pages. CPU only; the training pages take the longest (800,035 records).
set -euo pipefail; source scripts/env.sh
W=${WORKERS:-12}
$KIT benchmarks/kit_images.py training --workers "$W"                                # cache/kit_rgb: image student training
for d in ptbxl cpsc2018 csn; do
  $KIT benchmarks/kit_images.py benchmark --dataset $d --workers "$W"                # degraded test pages (the headline)
  $KIT benchmarks/kit_images.py benchmark --dataset $d --clean --workers "$W"        # the same pages undegraded
  $KIT benchmarks/kit_images.py benchmark --dataset $d --whole --workers "$W"        # whole pages, ECG-Scan's native input
  $KIT benchmarks/kit_images.py pages --dataset $d --workers "$W"                    # whole 200 dpi pages for the digitizers
done
