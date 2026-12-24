#!/usr/bin/env bash
set -euo pipefail

if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate vis
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python tools/check_cgtd.py benchmark exp/uniformer_s_asym_d_cgtd_c_3x32_ucf101_scratch/config.yaml "$@"
