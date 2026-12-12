#!/usr/bin/env bash
# The signal encoder (teacher). Usage: scripts/03_train_teacher.sh SEED stmt|nostmt   (paper: 42 43 44, both)
# One GPU; ~1.3 h per run on an RTX PRO 4500. The checkpoint is the epoch with the best online PTB-XL probe (validation).
set -euo pipefail; source scripts/env.sh
SEED=${1:?seed}; KIND=${2:?stmt or nostmt}
W=$([[ $KIND == stmt ]] && echo 1 || echo 0); ST=$([[ $KIND == stmt ]] && echo _stmt)
$PY pretrain/pretrain_jepa.py --dataset mimic --patch-embed kors_amp --attention local_global --local-window 5 \
  --artifact-p 0.75 --artifact-snr 0 24 --w-statements "$W" --seed "$SEED" --epochs 10 --mask-ratio 0.7 --lr 3e-4 \
  --batch-size 64 --predictor-depth 8 --num-workers "${WORKERS:-3}" \
  --tag "v2_localglobal_w5_art${ST}$(seed_suffix "$SEED")_pred8_mask0.7_lr3e-4_ep10"
