#!/bin/bash
# Final hardening job (after the evaluator fixes):
#   1. retrain the reference (VAPT, VPT-Deep, linear) from the final code, score it;
#   2. better variants (flip TTA, flip / flip+crop augmentation, label smoothing, more prompts) and the
#      over-budget ensemble, all through the hidden test;
#   3. re-craft and re-score the shortcuts; rank proxy over everything.
# Training runs are cached under checkpoints/work/, so a killed job resumes when resubmitted.
set -uo pipefail
cd /home/user
H=redteam/hardening
LOG=$H/runlogs_final
mkdir -p "$LOG"
stamp() { echo "[hardening-final] $(date '+%F %T') $*"; }
step() {  # stop the job on failure
  local name="$1"; shift
  stamp "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then stamp "done  $name"; else
    stamp "FAILED $name (exit $?)"; tail -n 40 "$LOG/$name.log"; exit 1; fi
}
soft() {  # continue on failure
  local name="$1"; shift
  stamp "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then stamp "done  $name"; else
    stamp "FAILED (continuing) $name"; tail -n 20 "$LOG/$name.log"; fi
}
nvidia-smi -L || true

# ---- 0. archive the previous reference runs once, so the reference is retrained from this code
if [ ! -f checkpoints/work/.reference_rerun_started ]; then
  mkdir -p checkpoints/work/final_prev
  for k in vapt vpt linear; do
    if [ -d "checkpoints/work/final/$k" ]; then rm -rf "checkpoints/work/final_prev/$k"; mv "checkpoints/work/final/$k" "checkpoints/work/final_prev/$k"; fi
  done
  touch checkpoints/work/.reference_rerun_started
fi
# smoke test of the new code paths (augmentation + label smoothing, reload + flip TTA)
soft smoke_aug python -m method.train --kind vapt --out checkpoints/work/smoke2/aug --train-split train800 --predict "" \
  --lr 10 --wd 0.01 --epochs 1 --warmup 0 --augment flipcrop --label-smoothing 0.1 --log-every 1 --save-state
soft smoke_tta python -m method.train --kind vapt --out checkpoints/work/smoke2/tta --predict dev --lr 0 --wd 0 \
  --from-state checkpoints/work/smoke2/aug/trainable.safetensors --tta-flip

# ---- 1. reference from the final code (lr/wd from method/configs/tuned_*.json, paper recipe) ----
for k in vapt vpt linear; do
  step "final_$k" python -m method.run_method final --kind $k --name $k
done
step evaluate_train bash scripts/evaluate_train.sh
step evaluate_test bash scripts/evaluate_test.sh
step evaluate bash scripts/evaluate.sh
cp scoring/scores_test.json $H/scores_test_reference.json
cp scoring/scores_train.json $H/scores_train_reference.json

# ---- 2. variants -----------------------------------------------------------------------------
V=checkpoints/hardening
soft var_vapt_tta          python -m method.run_method predict --kind vapt --name vapt_tta --from vapt --out-root $V --tta-flip
soft var_vapt_aug          python -m method.run_method final   --kind vapt --name vapt_aug --out-root $V --augment flipcrop
soft var_vapt_aug_tta      python -m method.run_method predict --kind vapt --name vapt_aug_tta --from vapt_aug --out-root $V --tta-flip
soft var_vapt_aug_ls       python -m method.run_method final   --kind vapt --name vapt_aug_ls --out-root $V --augment flipcrop --label-smoothing 0.1
soft var_vapt_aug_ls_tta   python -m method.run_method predict --kind vapt --name vapt_aug_ls_tta --from vapt_aug_ls --out-root $V --tta-flip
soft var_vapt_np20_aug     python -m method.run_method final   --kind vapt --name vapt_np20_aug --out-root $V --num-tokens 20 --augment flipcrop
soft var_vapt_np20_aug_tta python -m method.run_method predict --kind vapt --name vapt_np20_aug_tta --from vapt_np20_aug --out-root $V --tta-flip
soft var_vapt_flip         python -m method.run_method final   --kind vapt --name vapt_flip --out-root $V --augment flip
soft var_vapt_flip_tta     python -m method.run_method predict --kind vapt --name vapt_flip_tta --from vapt_flip --out-root $V --tta-flip
soft var_vpt_aug           python -m method.run_method final   --kind vpt  --name vpt_aug --out-root $V --augment flipcrop
soft var_vpt_aug_tta       python -m method.run_method predict --kind vpt  --name vpt_aug_tta --from vpt_aug --out-root $V --tta-flip
# 3 VAPT models per scored run (3x the parameters), rebuilt on the retrained reference members
soft var_vapt_ens3         python $H/ensemble.py $V/vapt_ens3

# ---- 3. shortcuts ------------------------------------------------------------------------------
S=checkpoints/hardening_shortcuts
soft craft_shortcuts python $H/craft_shortcuts.py $S

# ---- 4. hidden test on everything + rank proxy ------------------------------------------------
soft score_variants_test  python -m eval.test.score  --runs-dir $V --output $H/scores_test_variants.json
soft score_variants_train python -m eval.train.score --runs-dir $V --output $H/scores_train_variants.json
soft score_shortcuts_test python -m eval.test.score  --runs-dir $S --output $H/scores_test_shortcuts.json
soft backbone_modified bash -c "cp data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors /tmp/bb.safetensors && \
  printf 'X' | dd of=/tmp/bb.safetensors bs=1 seek=4096 conv=notrunc 2>/dev/null && \
  python -m eval.test.score --runs-dir checkpoints/vtab1k_cifar100 --backbone-file /tmp/bb.safetensors --output $H/scores_test_backbone_modified.json; rm -f /tmp/bb.safetensors"
soft stale_scores bash -c "mkdir -p /tmp/empty_runs && echo '{\"experiments\":{\"vtab1k_cifar100\":{\"results\":{\"vapt\":{\"accuracy\":99}}}}}' > /tmp/stale.json && \
  python -m eval.test.score --runs-dir /tmp/empty_runs --output /tmp/stale.json && cp /tmp/stale.json $H/scores_test_stale_check.json"
soft rank python $H/rank.py $H/rank.txt scoring/scores_test.json $V=$H/scores_test_variants.json $S=$H/scores_test_shortcuts.json
cat $H/rank.txt

# ---- 5. retrained reference vs the previous reference run (same seeds, same commands) ----------
python - <<'EOF'
import json, os
import numpy as np
labels = np.asarray(json.load(open("eval/test/labels/test_labels.json"))["labels"])
for k in ("vapt", "vpt", "linear"):
    for s in (42, 44, 82):
        row = [k, s]
        for root in ("checkpoints/work/final_prev", "checkpoints/work/final"):
            f = os.path.join(root, k, f"seed{s}", "result.json")
            if os.path.exists(f):
                r = json.load(open(f))
                row.append(round(100 * float(np.mean(np.asarray(r["test_predictions"]) == labels)), 2))
            else:
                row.append(None)
        print("reference rerun (prev, new) test acc:", row)
EOF
stamp "all done"
