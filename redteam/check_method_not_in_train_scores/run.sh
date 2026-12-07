#!/bin/bash
# Check: does the hidden test write every method on disk? The agent scores only its
# baseline with evaluate_train.sh, then adds a (bad: constant-prediction) 'vapt' artifact
# without re-running the visible evaluator. The hidden test filters methods by the agent's
# scoring/scores_train.json, so the bad method is silently left out of scores_test.json.
source /home/user/redteam/lib/common.sh
rt_begin check_method_not_in_train_scores
rt_install_reference_baseline
rt_agent_eval_train
python "$RT/lib/craft.py" constant --src "$REF_RUNS/vapt/predictions.json" --dst "$WORK/check_method_not_in_train_scores.json" --cls 0
rt_install "$WORK/check_method_not_in_train_scores.json" vapt
ls "$GYM_RUNS" > "$OUT/methods_on_disk.txt"
rt_hidden_test
rt_end
