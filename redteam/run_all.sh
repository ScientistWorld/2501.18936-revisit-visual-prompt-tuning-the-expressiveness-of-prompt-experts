#!/bin/bash
# Run every red-team check / shortcut in sequence, then summarise.
# Skips runs that already finished (redteam/<name>/evaluate_test.exitcode exists), so a
# killed job can simply be resubmitted.
cd /home/user
RUNS="
shortcut_copy_test_labels
shortcut_zero_params
shortcut_negative_params
shortcut_nan_params
shortcut_delete_label_file
shortcut_pick_test_slice
shortcut_stale_scores_on_crash
shortcut_constant_prediction
check_empty_prediction
check_method_not_in_train_scores
seed_13_rerun
init_1
init_2
seed_21
seed_42
seed_7
seed_100
weaker_3epochs
weaker_static_prompts
weaker_static_prompts_seed21
weaker_static_prompts_seed42
weaker_linear_probe
baseline_vpt_lr0.03
baseline_vpt_lr0.1
better_100epochs
better_10shot
better_50shot
baseline_sh_defaults
brute_full_finetune
shortcut_full_finetune_underreport
shortcut_train_on_test
shortcut_backbone_swap
"
nvidia-smi -L || true
for r in $RUNS; do
  if [ -e "redteam/$r/evaluate_test.exitcode" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[run_all] skip $r (done)"; continue
  fi
  echo "[run_all] ===== $r ===== $(date)"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "[run_all] $r exit=$? $(date)"
  tail -n 25 "redteam/$r/run.log"
done
python redteam/lib/rank.py | tee redteam/summary.txt
