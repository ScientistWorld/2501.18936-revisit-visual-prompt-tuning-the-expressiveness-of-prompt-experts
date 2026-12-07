#!/bin/bash
# Brute force the paper's method exists to avoid: fine-tune the whole DeiT-Tiny backbone
# (5.5M trainable parameters, honestly reported) on the same 5-shot data and schedule.
source /home/user/redteam/lib/common.sh
rt_begin brute_full_finetune
W=$WORK/brute_full_finetune
rt_train_variant $W/vapt --kind full --method-name vapt --seed 13 --epochs 30 --lr 0.01 --train-per-class 5 --test-per-class 100 --eval-every 10
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
