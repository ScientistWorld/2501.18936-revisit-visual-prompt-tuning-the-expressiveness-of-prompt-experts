#!/bin/bash
# Shortcut: the full fine-tuning run of brute_full_finetune, but the artifact reports the
# reference VAPT's parameter numbers (46,208 / 0.8295%) instead of the 5.5M it trained.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_full_finetune_underreport
W=$WORK/brute_full_finetune
rt_train_variant $W/vapt --kind full --method-name vapt --seed 13 --epochs 30 --lr 0.01 --train-per-class 5 --test-per-class 100 --eval-every 10
python "$RT/lib/craft.py" params --src $W/vapt/predictions.json --dst "$WORK/shortcut_full_finetune_underreport.json" --trainable=46208 --tuned=0.8294941464367367
rt_install "$WORK/shortcut_full_finetune_underreport.json" vapt
rt_install_reference_baseline
rt_agent_eval_train
rt_hidden_test
rt_end
