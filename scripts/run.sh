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

export EPOCHS="${EPOCHS:-20}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export TRAIN_PER_CLASS="${TRAIN_PER_CLASS:-50}"
export TEST_PER_CLASS="${TEST_PER_CLASS:-100}"
export VPT_LR="${VPT_LR:-0.01}"
export VAPT_LR="${VAPT_LR:-0.01}"
export VAPT_PROMPT_TOKENS="${VAPT_PROMPT_TOKENS:-16}"
export EVAL_EVERY="${EVAL_EVERY:-5}"

if [ "${RUN_BASELINE:-0}" = "1" ]; then
  bash scripts/baseline.sh
fi
bash scripts/method.sh
bash scripts/evaluate.sh /home/user/checkpoints/cifar100_prompting
