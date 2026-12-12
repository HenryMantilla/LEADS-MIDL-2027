# Shared settings of every script (source it; run the scripts from the repository root).
# Raw data (PhysioNet downloads); datasets/ and config/ read these variables.
export MIMIC_ROOT=${MIMIC_ROOT:?set MIMIC_ROOT to the MIMIC-IV-ECG 1.0 matched-subset folder}
export PTBXL_ROOT=${PTBXL_ROOT:?set PTBXL_ROOT to the PTB-XL 1.0.3 folder}
export CPSC2018_ROOT=${CPSC2018_ROOT:?set CPSC2018_ROOT to the folder holding cpsc_2018/}
export CSN_ROOT=${CSN_ROOT:?set CSN_ROOT to the Chapman-Shaoxing-Ningbo (ecg-arrhythmia 1.0.0) folder}
PY=${PY:-.venv/bin/python}                       # this repository's environment (uv sync)
KIT=${KIT:-third_party/kit-venv/bin/python}      # ECG-Image-Kit's own environment (old numpy / imgaug pins)
SEEDS=(42 43 44)                                  # pretraining seeds (teacher and image student)
PROBE_SEEDS=(42 43 44)                            # linear-probe seeds of every benchmark row
seed_suffix() { [[ $1 == 42 ]] && echo "" || echo "_seed$1"; }   # result / checkpoint names: seed 42 has no suffix
teacher_ckpt() { echo "checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_art$([[ $2 == stmt ]] && echo _stmt)$(seed_suffix "$1")_pred8_mask0.7_lr3e-4_ep10.pt"; }
image_tag() { echo "kit_free_clip_$2_nolab_pred8teacher_nomask_nomeas_allmimic$(seed_suffix "$1")"; }
probe() { local tag=$1; shift   # one benchmark row: benchmarks/results/<tag>.json, .md and _bootstrap.npz
  [[ -f benchmarks/results/${tag}_bootstrap.npz ]] && { echo "have $tag"; return 0; }
  $PY benchmarks/merl_linear_probe.py "$@" --seeds "${PROBE_SEEDS[@]}" --tag "$tag"; }
