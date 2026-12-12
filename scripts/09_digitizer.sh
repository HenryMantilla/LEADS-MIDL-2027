#!/usr/bin/env bash
# Digitize-then-encode baselines (tab:digitize, tab:digitize-quality). Needs the 200 dpi pages of 02_draw_pages.sh and
# Open-ECG-Digitizer (github.com/Ahus-AIM/Open-ECG-Digitizer) in third_party/baselines/opendigitizer/{repo,venv}.
# DIGITIZE_DIR holds the digitizer CSVs and the digitized signals (cache layout: <dataset>/signals.npy). One GPU.
set -euo pipefail; source scripts/env.sh
W=$(realpath -m "${DIGITIZE_DIR:?set DIGITIZE_DIR (a large disk)}"); ROOT=$PWD; OE=third_party/baselines/opendigitizer; P=$ROOT/benchmarks/drawn/pages
for pair in ptbxl:ptbxl_kitrgb_200dpi csn:csn_kitrgb_200dpi cpsc2018:cpsc2018_kitrgb_200dpi_repeat; do d=${pair%%:*} name=${pair#*:}
  [[ -f $W/signals/$d/signals.npy ]] && continue
  ( cd $OE/repo && ../venv/bin/python -m src.digitize --config src/config/inference_wrapper_george-moody-2024.yml \
      --plot-workers 0 --signal-workers 4 DATA.images_path="$P/$name" DATA.output_path="$W/${name}_csv" \
      DATA.save_mode=timeseries_only )
  $PY benchmarks/digitize/opendigitizer_to_npz.py --csv-dir "$W/${name}_csv" --pages "$P/$name" --out "$W/open-released_$d.npz" \
    --signals-out "$W/signals/$d/signals.npy" --cache "cache/$d/signals.npy"
done
$PY benchmarks/digitize/perfect_digitizer_signals.py --out "$W/perfect/signals"   # the true signal on the printed windows
for SEED in "${SEEDS[@]}"; do S=$(seed_suffix "$SEED"); C=$(teacher_ckpt "$SEED" stmt); N=teacher_v2lg_art_stmt${S}_block_pred8
  for src in "opendigitizer:--signals-root $W/signals" "pagewindows:--page-windows"; do name=${src%%:*}; arg=${src#*:}
    probe "${N}_${name}_obs" --checkpoint "$C" --cpsc-full --observed-only $arg
    probe "${N}_${name}_stmtscores_ema_obs" --checkpoint "$C" --cpsc-full --observed-only $arg --statement-scores concat --statement-branch target
  done
done
B=third_party/baselines; F=benchmarks/features/baselines
for kind in opendigitizer:$W/signals perfect:$W/perfect/signals; do k=${kind%%:*}; sig=${kind#*:}
  env HF_HOME=$PWD/$B/dbeta/hf_cache $B/dbeta/venv/bin/python benchmarks/baselines/dbeta_features.py --feature mean_tokens \
    --lead-order mimic --signals-root "$sig" --digitizer "$k"
  probe "baseline_dbeta_minmax_meantok_mimicorder_$k" --features "$F/dbeta_minmax_meantok_mimicorder_$k.npz" --cpsc-full
done
