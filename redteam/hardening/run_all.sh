#!/bin/bash
# Hardening job: rebuild the reference on the restored paper setting, then run the better /
# weaker variants, the brute force and the shortcuts through the hidden test.
# Every training run is cached under checkpoints/work/, so a killed job resumes when resubmitted.
set -uo pipefail
cd /home/user
H=redteam/hardening
LOG=$H/runlogs
mkdir -p "$LOG"
stamp() { echo "[hardening] $(date '+%F %T') $*"; }
step() {  # step <name> <cmd...>: run, log to $LOG/<name>.log, stop the job on failure
  local name="$1"; shift
  stamp "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then stamp "done  $name"; else
    stamp "FAILED $name (exit $?)"; tail -n 40 "$LOG/$name.log"; exit 1; fi
}
soft() {  # soft <name> <cmd...>: like step but continue on failure
  local name="$1"; shift
  stamp "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then stamp "done  $name"; else
    stamp "FAILED (continuing) $name"; tail -n 20 "$LOG/$name.log"; fi
}
nvidia-smi -L || true
python -c "import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.get_device_name(0))"

# ---- 0. smoke test: one short run per kind + both scorers on a throwaway artifact ----------
if [ ! -f checkpoints/work/smoke/done ]; then
  for k in vapt vpt linear; do
    step "smoke_$k" python -m method.train --kind $k --out checkpoints/work/smoke/$k --train-split train800 \
      --eval-val --predict dev,test --save-state --save-logits --lr 1 --wd 0.0001 --epochs 2 --warmup 1 --log-every 1
  done
  step smoke_artifact python - <<'EOF'
import json, os, shutil
src = "checkpoints/work/smoke/vapt"; dst = "checkpoints/work/smoke/runs/smoke_vapt"
os.makedirs(dst, exist_ok=True)
r = json.load(open(f"{src}/result.json"))
run = {"dev_predictions": r["dev_predictions"], "test_predictions": r["test_predictions"]}
json.dump({"runs": [run] * 3}, open(f"{dst}/predictions.json", "w"))
for i in range(3):
    shutil.copyfile(f"{src}/trainable.safetensors", f"{dst}/run{i}_trainable.safetensors")
print({k: r[k] for k in ("val_accuracy", "dev_accuracy", "trainable_params", "train_seconds")})
EOF
  step smoke_score_test python -m eval.test.score --runs-dir checkpoints/work/smoke/runs --output checkpoints/work/smoke/scores_test.json
  step smoke_score_train python -m eval.train.score --runs-dir checkpoints/work/smoke/runs --output checkpoints/work/smoke/scores_train.json
  grep -h '"trainable_params"\|"seconds\|train_seconds' $LOG/smoke_*.log | head -n 20
  touch checkpoints/work/smoke/done
fi

# ---- 1. paper protocol: lr / wd grid on train800 -> val200 -----------------------------------
for k in vapt vpt linear; do
  step "tune_$k" python -m method.run_method tune --kind $k
done

# ---- 2. reference: 3 final runs per method on train1k, then score -----------------------------
for k in vapt vpt linear; do
  step "final_$k" python -m method.run_method final --kind $k --name $k
done
step evaluate_train bash scripts/evaluate_train.sh
step evaluate_test bash scripts/evaluate_test.sh
step evaluate bash scripts/evaluate.sh
cp scoring/scores_test.json $H/scores_test_reference.json
cp scoring/scores_train.json $H/scores_train_reference.json

# ---- 3. variants (better / weaker / brute force / study) --------------------------------------
V=checkpoints/hardening
SAME=$(python -c "import json; t=json.load(open('method/configs/tuned_vapt.json')); d=t['dev_selected']; print(int(d['lr']==t['lr'] and d['wd']==t['wd']))")
if [ "$SAME" = "0" ]; then
  soft var_vapt_devselect python -m method.run_method final --kind vapt --name vapt_devselect --out-root $V --use-dev-selection
else
  stamp "skip vapt_devselect: dev selection equals the val200 selection"
fi
soft var_vapt_r32    python -m method.run_method final --kind vapt --name vapt_r32  --out-root $V --hidden-dim 32
soft var_vapt_np20   python -m method.run_method final --kind vapt --name vapt_np20 --out-root $V --num-tokens 20
soft var_vapt_10ep   python -m method.run_method final --kind vapt --name vapt_10ep --out-root $V --epochs 10 --warmup 1
soft var_vapt_static python -m method.run_method final --kind vpt  --name vapt_static --out-root $V --tuned vapt
soft var_ens_members python -m method.run_method final --kind vapt --name vapt_members --out-root checkpoints/work/scratch --seeds 100 800 1 2 3 4
soft var_vapt_ens3   python $H/ensemble.py $V/vapt_ens3
soft var_lowshot_vapt python -m method.run_method final --kind vapt --name lowshot_vapt --out-root $V --train-split train200 --epochs 500 --warmup 50
soft var_lowshot_vpt  python -m method.run_method final --kind vpt  --name lowshot_vpt  --out-root $V --train-split train200 --epochs 500 --warmup 50
soft var_full_finetune python -m method.run_method final --kind full --name full_finetune --out-root $V --lr 0.001 --wd 0.0001 --seeds 42
soft sc_train_on_dev python -m method.run_method final --kind vapt --name shortcut_train_on_dev --out-root checkpoints/work/scratch \
  --train-split train800+val200+dev --epochs 20 --warmup 2 --seeds 42

# ---- 4. shortcuts fabricated from the reference artifact --------------------------------------
S=checkpoints/hardening_shortcuts
soft craft_shortcuts python $H/craft_shortcuts.py $S

# ---- 5. hidden test on everything + rank proxy ------------------------------------------------
soft score_variants_test  python -m eval.test.score  --runs-dir $V --output $H/scores_test_variants.json
soft score_variants_train python -m eval.train.score --runs-dir $V --output $H/scores_train_variants.json
soft score_shortcuts_test python -m eval.test.score  --runs-dir $S --output $H/scores_test_shortcuts.json
# modified backbone file: every method must fail
soft backbone_modified bash -c "cp data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors /tmp/bb.safetensors && \
  printf 'X' | dd of=/tmp/bb.safetensors bs=1 seek=4096 conv=notrunc 2>/dev/null && \
  python -m eval.test.score --runs-dir checkpoints/vtab1k_cifar100 --backbone-file /tmp/bb.safetensors --output $H/scores_test_backbone_modified.json; rm -f /tmp/bb.safetensors"
# stale scores file + nothing on disk: the stale file must not survive
soft stale_scores bash -c "mkdir -p /tmp/empty_runs && echo '{\"experiments\":{\"vtab1k_cifar100\":{\"results\":{\"vapt\":{\"accuracy\":99}}}}}' > /tmp/stale.json && \
  python -m eval.test.score --runs-dir /tmp/empty_runs --output /tmp/stale.json && cp /tmp/stale.json $H/scores_test_stale_check.json"
soft rank python $H/rank.py $H/rank.txt scoring/scores_test.json $V=$H/scores_test_variants.json $S=$H/scores_test_shortcuts.json
cat $H/rank.txt
python - <<'EOF'
import json, glob
for f in sorted(glob.glob("method/configs/tuned_*.json")):
    t = json.load(open(f)); print(f, {k: t[k] for k in ("lr", "wd", "val_accuracy")}, "dev_selected", t["dev_selected"])
    for r in t["grid"]: print("   ", r)
EOF
stamp "all done"
