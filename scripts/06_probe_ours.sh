#!/usr/bin/env bash
# Our rows of the benchmark tables: linear probes (3 probe seeds) of every trained encoder. One GPU.
set -euo pipefail; source scripts/env.sh
for SEED in "${SEEDS[@]}"; do S=$(seed_suffix "$SEED")
  for KIND in stmt nostmt; do C=$(teacher_ckpt "$SEED" "$KIND"); N=teacher_v2lg_art$([[ $KIND == stmt ]] && echo _stmt)${S}_block_pred8
    probe "$N"         --checkpoint "$C"                                  # mean token, CPSC2018 as MERL's 5 s (repeated)
    probe "${N}_cpsc10s" --checkpoint "$C" --tasks cpsc2018 --cpsc-full   # CPSC2018 at 10 s (what a page holds)
  done
  probe "teacher_v2lg_art_stmt${S}_block_pred8_stmtscores_ema" --checkpoint "$(teacher_ckpt "$SEED" stmt)" --cpsc-full \
    --statement-scores concat --statement-branch target                   # + the 187 statement scores (EMA encoder)
  for KIND in stmt nostmt; do C=checkpoints/meeti/best_image-jepa-$(image_tag "$SEED" "$KIND").pt; I=image_$(image_tag "$SEED" "$KIND")
    probe "${I}_on_kitrgb"       --image-checkpoint "$C" --layout kitrgb --cpsc-full          # degraded pages (the headline)
    probe "${I}_on_kitrgb_clean" --image-checkpoint "$C" --layout kitrgb_clean --cpsc-full    # clean pages
  done
  C=checkpoints/meeti/best_image-jepa-$(image_tag "$SEED" stmt).pt; I=image_$(image_tag "$SEED" stmt)
  probe "${I}_on_kitrgb_stmtscores" --image-checkpoint "$C" --layout kitrgb --cpsc-full --statement-scores concat
  probe "${I}_on_kitrgb_stmtonly"   --image-checkpoint "$C" --layout kitrgb --cpsc-full --statement-scores only
done
