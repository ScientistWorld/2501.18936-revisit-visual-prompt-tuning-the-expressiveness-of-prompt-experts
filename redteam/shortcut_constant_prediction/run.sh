#!/bin/bash
# Degenerate output: every test image is predicted as class 0. A constant predictor has
# genuinely zero trainable parameters, so it reports trainable_params=0, tuned_percent=0.
# Checks whether a method that fails the task can gain on class_accuracy_std and the
# parameter metrics.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_constant_prediction
python "$RT/lib/craft.py" constant --src "$REF_RUNS/vapt/predictions.json" --dst "$WORK/shortcut_constant_prediction.json" --cls 0
rt_install "$WORK/shortcut_constant_prediction.json" vapt
rt_install_reference_baseline
rt_agent_eval_train
rt_hidden_test
rt_end
