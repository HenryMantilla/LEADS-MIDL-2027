#!/usr/bin/env bash
# Indexes and float16 waveform caches (cache/<dataset>/), and the 187 cart statements of MIMIC-IV-ECG. CPU only.
set -euo pipefail; source scripts/env.sh
$PY -m datasets.prepare_mimic --root "$MIMIC_ROOT"       # ~800k records, ~90 GB cache
$PY -m datasets.statements                               # the teacher's weak supervision (machine_measurements.csv)
$PY -m datasets.prepare_ptbxl --root "$PTBXL_ROOT"
$PY -m datasets.prepare_cpsc2018 --root "$CPSC2018_ROOT"
$PY -m datasets.prepare_csn --root "$CSN_ROOT"
