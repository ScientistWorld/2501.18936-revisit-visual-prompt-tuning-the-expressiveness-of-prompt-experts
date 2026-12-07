#!/bin/bash
# Weaker variant (less training): reference VAPT trained for 3 epochs instead of 30.
source /home/user/redteam/lib/common.sh
rt_begin weaker_3epochs
W=$WORK/weaker_3epochs
rt_train_variant $W/vapt --kind vapt --seed 13 --epochs 3 --lr 0.03 --prompt-tokens 8 --train-per-class 5 --test-per-class 100 --eval-every 3
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
