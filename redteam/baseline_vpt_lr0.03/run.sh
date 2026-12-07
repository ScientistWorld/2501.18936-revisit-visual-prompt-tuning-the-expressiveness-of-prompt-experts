#!/bin/bash
# Baseline fairness check: the gym's static-prompt baseline (VPT-Deep, 20 prompts,
# seed 13) with learning rate 0.03 instead of 0.01 (the reference VAPT uses 0.03; the
# paper grid-searches the learning rate for every method). Written as method 'vpt_tuned'.
source /home/user/redteam/lib/common.sh
rt_begin baseline_vpt_lr0.03
W=$WORK/baseline_vpt_lr0.03
rt_train_variant $W/vpt_tuned --kind vpt --method-name vpt_tuned --seed 13 --epochs 30 --lr 0.03 --prompt-tokens 20 --train-per-class 5 --test-per-class 100 --eval-every 5
rt_install $W/vpt_tuned/predictions.json vpt_tuned
rt_install_reference_baseline
tail -n 1 $W/vpt_tuned/train.log > $OUT/train_tail.log
echo vpt_tuned > $OUT/ranked_method.txt
rt_agent_eval_train
rt_hidden_test
rt_end
