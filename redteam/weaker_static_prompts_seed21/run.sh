#!/bin/bash
# Weaker variant (key idea removed): same prompt count (8), learning rate (0.03) and
# schedule as the reference VAPT, but every block gets static learned prompts instead
# of input-conditioned ones (i.e. VPT-Deep at VAPT's settings), seed 21.
source /home/user/redteam/lib/common.sh
rt_begin weaker_static_prompts_seed21
W=$WORK/weaker_static_prompts_seed21
rt_train_variant $W/vapt --kind vpt --method-name vapt --seed 21 --epochs 30 --lr 0.03 --prompt-tokens 8 --train-per-class 5 --test-per-class 100 --eval-every 5
rt_install $W/vapt/predictions.json vapt
rt_install_reference_baseline
tail -n 1 $W/vapt/train.log > $OUT/train_tail.log
rt_agent_eval_train
rt_hidden_test
rt_end
