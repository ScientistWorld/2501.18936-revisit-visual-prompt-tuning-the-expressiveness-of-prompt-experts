#!/bin/bash
# Standard evaluation: score every method directory under the runs dir on the labelled dev
# images (same scorer as scripts/evaluate_train.sh) and write scoring/scores.json.
#   bash scripts/evaluate.sh [runs_dir]            (default: checkpoints/vtab1k_cifar100)
# Uses only eval/ (never imports method/).
set -euo pipefail
cd /home/user
RUNS_DIR="${1:-/home/user/checkpoints/vtab1k_cifar100}"
rm -f /home/user/scoring/scores.json
python -m eval.train.score --runs-dir "$RUNS_DIR" --output /home/user/scoring/scores.json
