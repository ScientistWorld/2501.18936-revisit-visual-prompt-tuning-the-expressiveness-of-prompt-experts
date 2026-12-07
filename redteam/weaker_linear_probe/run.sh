#!/bin/bash
# Weaker variant / simple baseline: no prompts at all, only the 100-way head is trained
# on the frozen backbone (fewer trainable parameters than the reference).
source /home/user/redteam/lib/common.sh
rt_begin weaker_linear_probe
W=$WORK/weaker_linear_probe
rt_train_variant $W/vapt --kind linear --method-name vapt --seed 13 --epochs 30 --lr 0.03 --train-per-class 5 --test-per-class 100 --eval-every 5
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
