#!/usr/bin/env bash
# Signal recovery from the latents (tab:recovery): the teacher's decoder (04_train_decoder.sh) on the image students'
# predicted latents and on a shared readout of their frozen features, PTB-XL test pages. One GPU.
set -euo pipefail; source scripts/env.sh
for SEED in "${SEEDS[@]}"; do R=$(image_tag "$SEED" stmt)
  $PY benchmarks/recovery_readout.py --image-checkpoint "checkpoints/meeti/best_image-jepa-$R.pt" --tag "$R"
done
