#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

OUTPUT_ROOT="${OUTPUT_ROOT:-/home/user/checkpoints/cifar100_prompting}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-cifar100_low_data_prompting}"
OUT_DIR="$OUTPUT_ROOT/vpt"
mkdir -p "$OUT_DIR"

python -m method.train_prompting \
  --kind vpt \
  --output-dir "$OUT_DIR" \
  --epochs "${EPOCHS:-5}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --lr "${VPT_LR:-0.01}" \
  --weight-decay "${VPT_WEIGHT_DECAY:-0.0001}" \
  --seed "${SEED:-13}" \
  --train-per-class "${TRAIN_PER_CLASS:-50}" \
  --test-per-class "${TEST_PER_CLASS:-20}" \
  --prompt-tokens "${VPT_PROMPT_TOKENS:-20}" \
  --eval-every "${EVAL_EVERY:-1}"

bash scripts/evaluate.sh "$OUTPUT_ROOT" "$EXPERIMENT_NAME"
