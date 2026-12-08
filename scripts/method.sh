#!/bin/bash
# Run the paper's method (VAPT) with the paper's protocol and write its artifact to
# checkpoints/vtab1k_cifar100/vapt/.
#   1. lr / weight-decay grid search on train800 -> val200 (skipped when
#      method/configs/tuned_vapt.json exists; set RETUNE=1 to redo it);
#   2. three final runs (seeds 42, 44, 82) on all 1,000 training images, 100 epochs.
set -euo pipefail
cd /home/user
if [ ! -f method/configs/tuned_vapt.json ] || [ "${RETUNE:-0}" = "1" ]; then
  python -m method.run_method tune --kind vapt
fi
python -m method.run_method final --kind vapt --name vapt
bash scripts/evaluate.sh
