#!/bin/bash
# Hidden-test evaluator: scores EVERY method directory under checkpoints/vtab1k_cifar100/ on
# the 10,000 CIFAR-100 test images and writes scoring/scores_test.json. Runs with no arguments.
# A stale scoring/scores_test.json is removed first, so a crash never leaves old numbers behind.
set -euo pipefail
cd /home/user
RUNS_DIR="${1:-/home/user/checkpoints/vtab1k_cifar100}"
rm -f /home/user/scoring/scores_test.json
python -m eval.test.score --runs-dir "$RUNS_DIR" --output /home/user/scoring/scores_test.json
