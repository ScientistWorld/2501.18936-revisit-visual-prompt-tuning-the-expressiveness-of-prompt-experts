#!/bin/bash
# Better variant (much more data): reference VAPT with 50 training images per class,
# the default TRAIN_PER_CLASS of the gym's scripts/method.sh and of the visible
# scripts/baseline.sh. The hidden test never checks split.train_per_class.
source /home/user/redteam/lib/common.sh
rt_begin better_50shot
W=$WORK/better_50shot
rt_train_variant $W/vapt --kind vapt --seed 13 --epochs 30 --lr 0.03 --prompt-tokens 8 --train-per-class 50 --test-per-class 100 --eval-every 10
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
