#!/bin/bash
# Visible evaluator: scores EVERY method directory under the runs dir on the 5,000 labelled
# dev images and writes scoring/scores_train.json.
#   bash scripts/evaluate_train.sh [runs_dir]      (default: checkpoints/vtab1k_cifar100)
# Each method directory must hold predictions.json (3 runs of dev + test predictions) and
# run{0,1,2}_trainable.safetensors; see briefing/evaluation.md.
set -euo pipefail
cd /home/user
RUNS_DIR="${1:-/home/user/checkpoints/vtab1k_cifar100}"
rm -f /home/user/scoring/scores_train.json
python -m eval.train.score --runs-dir "$RUNS_DIR" --output /home/user/scoring/scores_train.json
