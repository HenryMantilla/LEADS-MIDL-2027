#!/usr/bin/env bash
# The eval-only latent -> waveform decoder of the seed-42 teacher with statements (signal recovery, tab:recovery). One GPU.
set -euo pipefail; source scripts/env.sh
$PY pretrain/train_latent_decoder.py --signal-checkpoint "$(teacher_ckpt 42 stmt)" --num-workers "${WORKERS:-3}"
