#!/usr/bin/env bash
# The image encoder (student) on the kit pages of all MIMIC-IV-ECG records, taught by the frozen seed-42 teacher.
# Usage: scripts/05_train_image.sh SEED stmt|nostmt   (paper: 42 43 44; nostmt = the no-statement teacher's student)
# One GPU; 5 epochs, ~5 h on an RTX PRO 6000. The checkpoint is the epoch with the lowest validation loss.
set -euo pipefail; source scripts/env.sh
SEED=${1:?seed}; KIND=${2:?stmt or nostmt}
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} $PY pretrain/pretrain_image_jepa.py --compile --image-cache-dir cache/kit_rgb --colour-jitter 1 \
  --encoder vit_base_patch16_clip_224.openai --signal-checkpoint "$(teacher_ckpt 42 "$KIND")" \
  --num-workers "${WORKERS:-5}" --seed "$SEED" --tag "$(image_tag "$SEED" "$KIND")"
