#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export EPOCHS="${EPOCHS:-30}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export TRAIN_PER_CLASS="${TRAIN_PER_CLASS:-5}"
export TEST_PER_CLASS="${TEST_PER_CLASS:-100}"
export VPT_LR="${VPT_LR:-0.01}"
export VAPT_LR="${VAPT_LR:-0.03}"
export VAPT_PROMPT_TOKENS="${VAPT_PROMPT_TOKENS:-8}"
export EVAL_EVERY="${EVAL_EVERY:-5}"

if [ "${RUN_MAIN:-0}" = "1" ]; then
  if [ "${RUN_BASELINE:-1}" = "1" ]; then
    bash scripts/baseline.sh
  fi
  bash scripts/method.sh
  bash scripts/evaluate.sh /home/user/checkpoints/cifar100_prompting
fi

if [ "${RUN_EXTRA_SEED:-1}" = "1" ]; then
  export SEED="${EXTRA_SEED:-21}"
  export OUTPUT_ROOT="/home/user/checkpoints/cifar100_prompting_seed${SEED}"
  export EXPERIMENT_NAME="cifar100_low_data_prompting_seed${SEED}"
  export MERGE_SCORES=1
  bash scripts/baseline.sh
  bash scripts/method.sh
  bash scripts/evaluate.sh "$OUTPUT_ROOT" "$EXPERIMENT_NAME"
fi
