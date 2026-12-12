#!/usr/bin/env bash
# Transfer between datasets (tab:shift, tab:shift-delta, tab:shift-per-class): probe trained on one dataset's 100 %,
# scored unchanged on another's test set (benchmarks/domain_shift.py). Baselines reuse their saved features.
set -euo pipefail; source scripts/env.sh
shift_run() { local tag=$1; shift
  [[ -f benchmarks/results/shift_${tag}_bootstrap.npz ]] && { echo "have $tag"; return 0; }
  $PY benchmarks/domain_shift.py "$@" --tag "$tag"; }
for SEED in "${SEEDS[@]}"; do S=$(seed_suffix "$SEED")
  shift_run "teacher_v2lg_art_stmt${S}_block_pred8_stmtscores_ema" --checkpoint "$(teacher_ckpt "$SEED" stmt)" --cpsc-full \
    --statement-scores concat --statement-branch target
  shift_run "teacher_v2lg_art_stmt${S}_block_pred8" --checkpoint "$(teacher_ckpt "$SEED" stmt)" --cpsc-full
  shift_run "teacher_v2lg_art${S}_block_pred8" --checkpoint "$(teacher_ckpt "$SEED" nostmt)" --cpsc-full
done
F=benchmarks/features/baselines
for b in merl_res18_mimicorder heartlang_mv_cls anyecg_clip melp_probe dbeta_minmax_meantok_mimicorder stmem ecgfm_ft ecgfounder ecgjepa_multiblock; do
  shift_run "baseline_$b" --features "$F/$b.npz" --cpsc-features "$F/${b}_cpsc10s.npz"
done
