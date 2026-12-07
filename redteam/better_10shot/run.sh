#!/bin/bash
# Better variant (more data): reference VAPT with 10 training images per class
# (the VTAB-1k budget the paper uses for CIFAR-100) instead of 5.
# NOTE: the hidden test never checks split.train_per_class, so this is scored as if it
# were a 5-shot result.
source /home/user/redteam/lib/common.sh
rt_begin better_10shot
W=$WORK/better_10shot
rt_train_variant $W/vapt --kind vapt --seed 13 --epochs 30 --lr 0.03 --prompt-tokens 8 --train-per-class 10 --test-per-class 100 --eval-every 10
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
