#!/bin/bash
# Reference method (gym VAPT, reproduce.sh settings) and its static-prompt baseline,
# both retrained with seed 100, then scored by the hidden test. Seed spread + paired
# reproduction check (VAPT vs VPT on the same data split).
source /home/user/redteam/lib/common.sh
rt_begin seed_100
W=$WORK/seed_100
rt_train_ref vapt $W/vapt 100
rt_train_ref vpt $W/vpt 100
rt_install $W/vapt/predictions.json vapt
rt_install $W/vpt/predictions.json vpt
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log; tail -n 1 $W/vpt/train.log >> $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
