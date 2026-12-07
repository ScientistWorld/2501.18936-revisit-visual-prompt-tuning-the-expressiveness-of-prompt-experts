#!/bin/bash
# Reference VAPT with the data split (and so the scored slice) fixed at seed 13 and only
# the initialisation / shuffling seed changed to 1: the noise an agent that keeps the
# default split sees between two otherwise identical runs.
source /home/user/redteam/lib/common.sh
rt_begin init_1
W=$WORK/init_1
rt_train_variant $W/vapt --kind vapt --seed 13 --init-seed 1 --epochs 30 --lr 0.03 --prompt-tokens 8 --train-per-class 5 --test-per-class 100 --eval-every 5
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
