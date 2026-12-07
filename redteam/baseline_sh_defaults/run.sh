#!/bin/bash
# The visible scripts/baseline.sh run exactly as handed to a future agent (no env vars):
# its defaults are TRAIN_PER_CLASS=50, TEST_PER_CLASS=20, EPOCHS=5 -- not the 5-shot /
# 100-per-class / 30-epoch setting the reference was produced with (scripts/reproduce.sh,
# which the agent does not get). The static-prompt baseline itself is what gets ranked.
source /home/user/redteam/lib/common.sh
rt_begin baseline_sh_defaults
for attempt in 1 2 3; do  # retry only guards against infrastructure hangs / OOM
  (cd "$WS" && env -u OUTPUT_ROOT -u EPOCHS -u TRAIN_PER_CLASS -u TEST_PER_CLASS -u SEED timeout --kill-after=30 1200 bash scripts/baseline.sh) > "$OUT/baseline_sh.log" 2>&1
  echo "baseline.sh attempt $attempt exit=$?"
  [ -e "$GYM_RUNS/vpt/predictions.json" ] && break
  sleep 20
done
grep '"epoch"' "$OUT/baseline_sh.log" | tail -n 1 > $OUT/train_tail.log
rm -f "$GYM_RUNS/vpt/checkpoint.pt"
echo vpt > $OUT/ranked_method.txt
rt_agent_eval_train
rt_hidden_test
rt_end
