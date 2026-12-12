#!/usr/bin/env bash
# Synthetic noise in pretraining (tab:noise-ablation). Usage: scripts/12_noise_ablation.sh SEED   (paper: 42 43 44)
# The teacher with statements, pretrained WITHOUT the synthetic artifacts (--artifact-p 0; everything else as
# 03_train_teacher.sh), against the teacher of 03_train_teacher.sh SEED stmt. Both are probed like the statement row
# of 06_probe_ours.sh, on clean test ECGs and with real MIT-BIH NSTDB noise added to the test ECGs only (probes fitted
# on clean ECGs): electrode motion, baseline wander and muscle artifact at 6 and 0 dB. Needs NSTDB_ROOT.
# One GPU; ~1 h of training plus ~1 h of probes per seed on an RTX PRO 4500.
set -euo pipefail; source scripts/env.sh
export NSTDB_ROOT=${NSTDB_ROOT:?set NSTDB_ROOT to the MIT-BIH Noise Stress Test Database folder (bw, em, ma)}
SEED=${1:?seed}; S=$(seed_suffix "$SEED")
NOART=checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_noart_stmt${S}_pred8_mask0.7_lr3e-4_ep10.pt
[[ -f $NOART ]] || $PY pretrain/pretrain_jepa.py --dataset mimic --patch-embed kors_amp --attention local_global \
  --local-window 5 --artifact-p 0 --w-statements 1 --seed "$SEED" --epochs 10 --mask-ratio 0.7 --lr 3e-4 \
  --batch-size 64 --predictor-depth 8 --num-workers "${WORKERS:-3}" \
  --tag "v2_localglobal_w5_noart_stmt${S}_pred8_mask0.7_lr3e-4_ep10"
for T in art noart; do
  C=$([[ $T == art ]] && teacher_ckpt "$SEED" stmt || echo "$NOART")
  N=teacher_v2lg_${T}_stmt${S}_block_pred8_stmtscores_ema       # the art clean row is 06_probe_ours.sh's statement row
  ROW=(--checkpoint "$C" --cpsc-full --statement-scores concat --statement-branch target)
  probe "$N" "${ROW[@]}"                                          # clean test ECGs
  for KIND in em bw ma; do for SNR in 6 0; do
    probe "${N}_nstdb_${KIND}${SNR}" "${ROW[@]}" --test-noise "$KIND" --test-snr "$SNR"
  done; done
done
