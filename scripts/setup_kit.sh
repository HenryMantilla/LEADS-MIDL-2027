#!/usr/bin/env bash
# ECG-Image-Kit (github.com/alphanumericslab/ecg-image-kit) at the commit our pages were drawn with, in its own
# environment: it needs old numpy / imgaug pins that clash with ours. Pages are deterministic per record (seed = cache row).
set -euo pipefail
git clone https://github.com/alphanumericslab/ecg-image-kit.git third_party/ecg-image-kit
git -C third_party/ecg-image-kit checkout 27b90f56896c9fc78b05a83ca14844ea2637aa0b
uv venv --python 3.11 third_party/kit-venv
uv pip install --python third_party/kit-venv/bin/python -r scripts/kit_requirements.txt
