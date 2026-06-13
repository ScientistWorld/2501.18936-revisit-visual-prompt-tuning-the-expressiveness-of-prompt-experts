#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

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

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh /home/user/checkpoints/cifar100_prompting
