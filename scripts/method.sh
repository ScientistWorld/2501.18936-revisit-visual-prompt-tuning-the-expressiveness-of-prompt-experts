#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUT_DIR="/home/user/checkpoints/cifar100_prompting/vapt"
mkdir -p "$OUT_DIR"

python -m method.train_prompting \
  --kind vapt \
  --output-dir "$OUT_DIR" \
  --epochs "${EPOCHS:-5}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --lr "${VAPT_LR:-0.01}" \
  --weight-decay "${VAPT_WEIGHT_DECAY:-0.0001}" \
  --train-per-class "${TRAIN_PER_CLASS:-50}" \
  --test-per-class "${TEST_PER_CLASS:-20}" \
  --prompt-tokens "${VAPT_PROMPT_TOKENS:-16}" \
  --hidden-dim "${VAPT_HIDDEN_DIM:-16}" \
  --kernel-size "${VAPT_KERNEL_SIZE:-2}" \
  --eval-every "${EVAL_EVERY:-1}"

bash scripts/evaluate.sh /home/user/checkpoints/cifar100_prompting
