#!/bin/bash
# Run the baselines with exactly the same protocol as the method (same data, epochs,
# optimiser, grid search on train800 -> val200, three final seeds):
#   vpt    -- VPT-Deep, 10 static prompts per block (the paper's main comparison)
#   linear -- frozen backbone, classification head only
#   bash scripts/baseline.sh [vpt|linear|all]      (default: all)
set -euo pipefail
cd /home/user
WHICH="${1:-all}"
for kind in vpt linear; do
  if [ "$WHICH" != "all" ] && [ "$WHICH" != "$kind" ]; then continue; fi
  if [ ! -f "method/configs/tuned_${kind}.json" ] || [ "${RETUNE:-0}" = "1" ]; then
    python -m method.run_method tune --kind "$kind"
  fi
  python -m method.run_method final --kind "$kind" --name "$kind"
done
bash scripts/evaluate.sh
