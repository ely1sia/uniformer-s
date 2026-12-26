#!/usr/bin/env bash
# Train UniFormer-XXS, UniFormer-XS and Swin-T sequentially, then evaluate each
# on test at best checkpoint and every 10 epochs (periodic checkpoints).
#
# Usage:
#   bash run_xxs_xs_swin.sh
#
# Optional env:
#   SEED=42              random seed
#   SAVE_EPOCH_PERIOD=10 save periodic checkpoint interval (set 0 to disable)
#   EVAL_EVERY=10        evaluate periodic checkpoints on test every N epochs
#   RESUME=1             resume incomplete dirs (same config)
#   RESTART=1            backup existing dirs and start fresh
#   TRAIN_EXTRA_ARGS="--no-amp"  optional extra train.py args (e.g. disable AMP for light models)
#
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SEED="${SEED:-42}"
SAVE_EPOCH_PERIOD="${SAVE_EPOCH_PERIOD:-10}"
EVAL_EVERY="${EVAL_EVERY:-10}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"

mkdir -p experiments
LOG="experiments/run_xxs_xs_swin_$(date +%Y%m%d_%H%M%S).log"
echo "================================================================"
echo "Training: uniformer_xxs -> uniformer_xs -> swin_t"
echo "Seed: $SEED | Save epoch period: $SAVE_EPOCH_PERIOD | Eval every: $EVAL_EVERY"
echo "Log file: $LOG"
echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

SEED="$SEED" \
SAVE_EPOCH_PERIOD="$SAVE_EPOCH_PERIOD" \
EVAL_EVERY="$EVAL_EVERY" \
CONTINUE_ON_ERROR="$CONTINUE_ON_ERROR" \
  bash run_experiments.sh uniformer_xxs uniformer_xs swin_t 2>&1 | tee "$LOG"

echo "================================================================"
echo "Finished at $(date '+%Y-%m-%d %H:%M:%S')"
echo "Full log saved to: $LOG"
echo "Summary: experiments/summary.md"
echo "================================================================"
