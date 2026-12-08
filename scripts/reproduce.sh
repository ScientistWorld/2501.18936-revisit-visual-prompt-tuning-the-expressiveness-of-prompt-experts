#!/bin/bash
# Reproduce the gym's reference end to end (one GPU): baselines (VPT-Deep, linear probe) and
# the paper's method (VAPT) on CIFAR-100 VTAB-1k with a frozen ViT-B/16 (ImageNet-21k),
# then score them on the dev images (scoring/scores.json, scoring/scores_train.json).
# Assumes scripts/download.sh has been run.
set -euo pipefail
cd /home/user
bash scripts/baseline.sh all
bash scripts/method.sh
bash scripts/evaluate_train.sh
