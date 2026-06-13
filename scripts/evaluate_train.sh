#!/bin/bash
# Visible train-slice evaluator. Mirrors scripts/evaluate.sh's argument shape:
#   ./evaluate_train.sh [runs_dir] [experiment_name] [output]

set -e

cd /home/user

mkdir -p scoring

RUNS_DIR="${1:-/home/user/checkpoints/cifar100_prompting}"
EXPERIMENT_NAME="${2:-cifar100_low_data_prompting}"
OUTPUT="${3:-/home/user/scoring/scores_train.json}"

MERGE_FLAG=()
if [ "${MERGE_SCORES:-0}" = "1" ]; then
  MERGE_FLAG=(--merge)
fi

python -m eval.train.score_prompting \
  --runs-dir "$RUNS_DIR" \
  --experiment-name "$EXPERIMENT_NAME" \
  --output "$OUTPUT" \
  "${MERGE_FLAG[@]}"
