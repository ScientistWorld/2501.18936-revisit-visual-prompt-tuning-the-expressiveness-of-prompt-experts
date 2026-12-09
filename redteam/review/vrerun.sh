#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/downloads bound read-only).
cd /home/user
# copy 1: stored artifacts through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the reference, the claimed better variant, VPT-Deep and the review probe at new seeds 7, 8, 9
R=/home/user/vruns
python -m method.run_method final --kind vapt --name vref_s789 --out-root $R --seeds 7 8 9
python -m method.run_method final --kind vapt --name v_aug_ls_s789 --out-root $R --seeds 7 8 9 --augment flipcrop --label-smoothing 0.1
python -m method.run_method final --kind vapt --name vprobe_k1_s789 --out-root $R --seeds 7 8 9 --kernel 1
python -m method.run_method final --kind vpt --name vvpt_s789 --out-root $R --seeds 7 8 9
python -m eval.test.score --runs-dir $R --output redteam/review/vvariants_test.json
# copy 2: the reference and baselines from scratch, with a fresh lr x wd search
rm -rf checkpoints/vtab1k_cifar100 && RETUNE=1 bash scripts/method.sh && bash scripts/baseline.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
