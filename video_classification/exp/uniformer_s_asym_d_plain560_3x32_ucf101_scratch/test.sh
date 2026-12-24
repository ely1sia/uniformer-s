#!/usr/bin/env bash
set -euo pipefail

if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate vis
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CKPT="${1:-./outputs/ucf101_uniformer_s_asym_d_plain560_3f_scratch/checkpoints/checkpoint_epoch_00150.pyth}"
shift || true

python tools/run_net.py \
  --cfg exp/uniformer_s_asym_d_plain560_3x32_ucf101_scratch/config.yaml \
  TRAIN.ENABLE False \
  TEST.ENABLE True \
  TEST.CHECKPOINT_FILE_PATH "$CKPT" \
  NUM_GPUS 1 \
  OUTPUT_DIR ./outputs/ucf101_uniformer_s_asym_d_plain560_3f_scratch_test \
  "$@"
