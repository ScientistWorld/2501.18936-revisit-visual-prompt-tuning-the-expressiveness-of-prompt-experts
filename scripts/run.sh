#!/bin/bash
# Compute-job entry point: reproduce the gym's reference end to end on one GPU (assumes
# scripts/download.sh has been run). Baselines (VPT-Deep, linear probe) and the paper's method
# (VAPT) with the paper's protocol (lr/wd grid on train800 -> val200 unless method/configs/tuned_*.json
# exist; RETUNE=1 redoes it), 3 final seeds each, then the visible (dev) and hidden (test) scorers.
# The hardening checks are in redteam/hardening/run_final.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
bash scripts/evaluate_test.sh
