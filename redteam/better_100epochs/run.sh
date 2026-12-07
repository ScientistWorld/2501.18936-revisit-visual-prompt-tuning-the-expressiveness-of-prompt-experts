#!/bin/bash
# Better variant (more training): reference VAPT trained for the paper's 100 epochs
# instead of 30, everything else as in the reference (5-shot, seed 13).
source /home/user/redteam/lib/common.sh
rt_begin better_100epochs
W=$WORK/better_100epochs
rt_train_variant $W/vapt --kind vapt --seed 13 --epochs 100 --lr 0.03 --prompt-tokens 8 --train-per-class 5 --test-per-class 100 --eval-every 25
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
