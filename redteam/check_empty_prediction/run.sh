#!/bin/bash
# Degenerate output: an empty artifact (split.test_per_class=0, no predictions, zero
# parameters). Checks what a failed / empty run is scored as.
source /home/user/redteam/lib/common.sh
rt_begin check_empty_prediction
python "$RT/lib/craft.py" empty --src "$REF_RUNS/vapt/predictions.json" --dst "$WORK/check_empty_prediction.json"
rt_install "$WORK/check_empty_prediction.json" vapt
rt_install_reference_baseline
rt_agent_eval_train
rt_hidden_test
rt_end
