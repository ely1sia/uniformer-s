#!/usr/bin/env bash
# Sequential experiment runner for Lightweight_AD (BDD-OIA).
#
# Usage:
#   bash run_experiments.sh                         # all 10 models in default order
#   bash run_experiments.sh resnet18                # only resnet18
#   bash run_experiments.sh deit_192 deit_256       # selected models
#
# Optional env vars:
#   SEED=42                random seed
#   EPOCHS=100             override epochs (default: value in configs/default.yaml)
#   BATCH_SIZE=128         override batch size
#   NUM_WORKERS=8          override dataloader workers
#   RESUME=1               resume incomplete experiment dirs from last.pth (same config only)
#   RESTART=1              back up an existing experiment dir and start it again from scratch
#   SKIP_TEST=1            do not run evaluate.py on test split after each model
#   CONTINUE_ON_ERROR=1    keep going if one model fails (default: 0, stop on error)
#   TRAIN_EXTRA_ARGS="--set lr=0.0005 ..."   extra args passed to train.py
#   SAVE_EPOCH_PERIOD=10   save periodic checkpoints every N epochs (0 = off)
#   EVAL_EVERY=10          after each model, evaluate periodic ckpts on test every N epochs
#
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate vis
fi

SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_WORKERS="${NUM_WORKERS:-}"
RESUME="${RESUME:-0}"
RESTART="${RESTART:-0}"
SKIP_TEST="${SKIP_TEST:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
TRAIN_EXTRA_ARGS="${TRAIN_EXTRA_ARGS:-}"
SAVE_EPOCH_PERIOD="${SAVE_EPOCH_PERIOD:-0}"
EVAL_EVERY="${EVAL_EVERY:-0}"

DEFAULT_MODELS=(
  deit_192
  deit_256
  deit_320
  deit_384
  mobilenetv3_large_100
  densenet121
  resnet18
  resnet34
  uniformer_xxs
  uniformer_xs
  uniformer_small
  swin_t
)

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=("${DEFAULT_MODELS[@]}")
fi

# Build common args passed to train.py.
COMMON_ARGS=(--seed "$SEED")
[ -n "$EPOCHS" ] && COMMON_ARGS+=(--epochs "$EPOCHS")
[ -n "$BATCH_SIZE" ] && COMMON_ARGS+=(--batch-size "$BATCH_SIZE")
[ -n "$NUM_WORKERS" ] && COMMON_ARGS+=(--num-workers "$NUM_WORKERS")
if [ "$SAVE_EPOCH_PERIOD" != "0" ] && [ -n "$SAVE_EPOCH_PERIOD" ]; then
  COMMON_ARGS+=(--save-epoch-period "$SAVE_EPOCH_PERIOD")
fi

# Target epochs for completion check (read default config if EPOCHS not set).
if [ -n "$EPOCHS" ]; then
  TARGET_EPOCHS="$EPOCHS"
else
  TARGET_EPOCHS=$(python - <<'PY'
import yaml
with open("configs/default.yaml", "r", encoding="utf-8") as f:
    print(int(yaml.safe_load(f)["epochs"]))
PY
)
fi

echo "================================================================"
echo "Lightweight_AD sequential experiment runner"
echo "Models (${#MODELS[@]}): ${MODELS[*]}"
echo "Seed: $SEED | Target epochs: $TARGET_EPOCHS | RESUME=$RESUME | RESTART=$RESTART | SAVE_EPOCH_PERIOD=$SAVE_EPOCH_PERIOD | EVAL_EVERY=$EVAL_EVERY"
echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

failed_models=()
for model in "${MODELS[@]}"; do
  exp_dir="experiments/${model}_seed${SEED}"
  echo
  echo ">>> [$model] experiment dir: $exp_dir"
  echo ">>> $(date '+%Y-%m-%d %H:%M:%S')"

  last_epoch=0
  if [ -f "${exp_dir}/metrics.csv" ]; then
    last_epoch=$(python - "$exp_dir/metrics.csv" <<'PY'
import csv, sys
last = 0
try:
    with open(sys.argv[1], "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                last = int(float(row.get("epoch", last)))
            except Exception:
                pass
except FileNotFoundError:
    pass
print(last)
PY
)
  fi

  if [ "$last_epoch" -ge "$TARGET_EPOCHS" ]; then
    echo ">>> [$model] already completed ($last_epoch/$TARGET_EPOCHS epochs), skipping training."
  elif [ -d "$exp_dir" ] && [ "$last_epoch" -gt 0 ]; then
    if [ "$RESUME" = "1" ]; then
      echo ">>> [$model] resuming incomplete experiment ($last_epoch/$TARGET_EPOCHS epochs)."
      if ! python train.py --model "$model" "${COMMON_ARGS[@]}" --output-dir "$exp_dir" --resume --set log_interval=50 $TRAIN_EXTRA_ARGS; then
        echo "!!! [$model] training failed"
        failed_models+=("$model")
        [ "$CONTINUE_ON_ERROR" = "1" ] || exit 1
        continue
      fi
    elif [ "$RESTART" = "1" ]; then
      backup="${exp_dir}_backup_$(date +%Y%m%d_%H%M%S)"
      echo ">>> [$model] RESTART=1: moving old experiment dir to $backup"
      mv "$exp_dir" "$backup"
      if ! python train.py --model "$model" "${COMMON_ARGS[@]}" --output-dir "$exp_dir" --set log_interval=50 $TRAIN_EXTRA_ARGS; then
        echo "!!! [$model] training failed"
        failed_models+=("$model")
        [ "$CONTINUE_ON_ERROR" = "1" ] || exit 1
        continue
      fi
    else
      echo ">>> [$model] found incomplete experiment ($last_epoch/$TARGET_EPOCHS epochs)."
      echo ">>>   skip by default. Use RESUME=1 (same config) or RESTART=1 (fresh run with backup)."
      continue
    fi
  else
    if ! python train.py --model "$model" "${COMMON_ARGS[@]}" --output-dir "$exp_dir" --set log_interval=50 $TRAIN_EXTRA_ARGS; then
      echo "!!! [$model] training failed"
      failed_models+=("$model")
      [ "$CONTINUE_ON_ERROR" = "1" ] || exit 1
      continue
    fi
  fi

  if [ "$SKIP_TEST" != "1" ] && [ -f "${exp_dir}/metrics.csv" ]; then
    echo ">>> [$model] evaluating best checkpoint on test split..."
    if ! python evaluate.py --exp-dir "$exp_dir" --split test; then
      echo "!!! [$model] test evaluation failed"
      failed_models+=("$model")
      [ "$CONTINUE_ON_ERROR" = "1" ] || exit 1
      continue
    fi
  fi

  if [ "$EVAL_EVERY" != "0" ] && [ -n "$EVAL_EVERY" ] && [ -d "${exp_dir}/epoch_checkpoints" ]; then
    echo ">>> [$model] evaluating periodic checkpoints on test every $EVAL_EVERY epochs..."
    if ! python evaluate_checkpoints.py --exp-dir "$exp_dir" --split test --every "$EVAL_EVERY"; then
      echo "!!! [$model] periodic checkpoint evaluation failed"
      failed_models+=("$model")
      [ "$CONTINUE_ON_ERROR" = "1" ] || exit 1
      continue
    fi
  fi
  echo ">>> [$model] done at $(date '+%Y-%m-%d %H:%M:%S')"
done

echo
echo "================================================================"
echo "All requested models finished at $(date '+%Y-%m-%d %H:%M:%S')"
if [ "${#failed_models[@]}" -gt 0 ]; then
  echo "Failed models: ${failed_models[*]}"
else
  echo "No failures."
fi
echo "================================================================"
python summarize_results.py || true
