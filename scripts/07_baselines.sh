#!/usr/bin/env bash
# Other groups' released encoders through the same probe. Each runs in its own environment with its own repository and
# weights under third_party/baselines/<model>/ (setup: the docstring of benchmarks/baselines/<model>_features.py).
# Each script writes benchmarks/features/baselines/<feature>.npz (and _cpsc10s.npz with --cpsc-full); every feature
# variant is probed, and the tables keep the one with the best validation AUROC (the rule for every baseline).
# Usage: scripts/07_baselines.sh MODEL   (merl melp anyecg heartlang stmem ecgjepa ecgfm ecgfounder dbeta ecgscan recipes)
set -euo pipefail; source scripts/env.sh
B=third_party/baselines; F=benchmarks/features/baselines
run_signal() {   # $1 = space-separated feature names; the rest = the feature command
  local feats=$1; shift
  "$@"; "$@" --cpsc-full                                                    # six tasks (CPSC2018 5 s), then CPSC2018 at 10 s
  for f in $feats; do
    probe "baseline_$f" --features "$F/$f.npz"
    probe "baseline_${f}_cpsc10s" --features "$F/${f}_cpsc10s.npz" --tasks cpsc2018 --cpsc-full
  done; }
case ${1:?model} in
  merl)       run_signal "merl_res18" $B/merl/venv/bin/python benchmarks/baselines/merl_features.py
              run_signal "merl_res18_mimicorder" $B/merl/venv/bin/python benchmarks/baselines/merl_features.py --lead-order mimic ;;
  melp)       run_signal "melp_probe melp_meantok" env HF_HOME=$PWD/$B/melp/hf_cache $B/melp/venv/bin/python benchmarks/baselines/melp_features.py ;;
  anyecg)     run_signal "anyecg_meantok anyecg_clip" $B/anyecgchat/venv/bin/python benchmarks/baselines/anyecgchat_features.py ;;
  heartlang)  run_signal "heartlang_mv_cls heartlang_mv_meantok heartlang_minmax3_cls heartlang_minmax3_meantok" \
                $B/heartlang/venv/bin/python benchmarks/baselines/heartlang_features.py --workers 4 ;;
  stmem)      run_signal "stmem" $B/stmem/venv/bin/python benchmarks/baselines/stmem_features.py ;;
  ecgjepa)    run_signal "ecgjepa_random ecgjepa_multiblock" $B/ecgjepa_kim/venv/bin/python -W ignore benchmarks/baselines/ecgjepa_features.py ;;
  ecgfm)      run_signal "ecgfm_pt ecgfm_ft" $B/ecgfm/venv/bin/python -W ignore benchmarks/baselines/ecgfm_features.py ;;
  ecgfounder) run_signal "ecgfounder" $B/ecgfounder/venv/bin/python -W ignore benchmarks/baselines/ecgfounder_features.py --workers 4 ;;
  dbeta)      D=(env HF_HOME=$PWD/$B/dbeta/hf_cache $B/dbeta/venv/bin/python benchmarks/baselines/dbeta_features.py)
              run_signal "dbeta_mv dbeta_minmax" "${D[@]}"
              run_signal "dbeta_minmax_meantok" "${D[@]}" --feature mean_tokens
              run_signal "dbeta_minmax_meantok_mimicorder" "${D[@]}" --feature mean_tokens --lead-order mimic ;;
  ecgscan)    # whole kit pages (its native input) and two more page inputs; pages hold CPSC2018 at 10 s: --cpsc-full everywhere
              E=(env HF_HOME=$PWD/$B/ecgscan/hf_cache $B/ecgscan/venv/bin/python benchmarks/baselines/ecgscan_features.py)
              "${E[@]}"; "${E[@]}" --input squash --workers 2; "${E[@]}" --input trace --workers 2
              for f in ecgscan_proj ecgscan_patchmean; do for m in "" _squash _trace; do
                probe "baseline_$f$m" --features "$F/$f$m.npz" --cpsc-full; done; done ;;
  recipes)    # the published probes' own settings on the same features: only to explain the published numbers
              for f in merl_res18 dbeta_minmax_meantok dbeta_minmax; do for r in dbeta_table10 merl_code; do
                $PY benchmarks/merl_linear_probe.py --features "$F/$f.npz" --recipe "$r" --seeds 42 --bootstrap 0 \
                  --tag "baseline_${f}_recipe_$r"; done; done ;;
  *) echo "unknown model $1"; exit 2 ;;
esac
