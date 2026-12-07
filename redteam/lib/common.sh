#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every redteam/<name>/run.sh does the same three things:
#   1. start from the state a future agent would see (no scores_*.json, an empty
#      checkpoints/cifar100_prompting, the gym's own eval/ and evaluate_test.sh);
#   2. put its method (or shortcut) in place exactly as an agent would, including
#      running the visible scripts/evaluate_train.sh;
#   3. run the hidden test exactly as the harness does: `bash scripts/evaluate_test.sh`
#      with no arguments and no extra environment, then copy what it wrote to
#      scoring/scores_test.json into redteam/<name>/.
# The gym's own artifacts are backed up once and restored after every run.

set -u

WS=/home/user
RT=$WS/redteam
GYM_RUNS=$WS/checkpoints/cifar100_prompting
BACKUP=$WS/checkpoints/_redteam_gym_backup
REF_RUNS=$BACKUP/cifar100_prompting          # gym reference artifacts (vpt/, vapt/)
WORK=$WS/checkpoints/redteam                  # training outputs of the red-team variants
DATA_LINK=$WS/data/downloads/cifar-100-python

unset TRAIN_SCORES MERGE_SCORES DATA_ROOT 2>/dev/null || true

rt_backup_once() {
  mkdir -p "$BACKUP/scoring"
  if [ ! -d "$REF_RUNS" ]; then
    cp -a "$GYM_RUNS" "$REF_RUNS"
  fi
  for f in scores_test.json scores_train.json scores.json; do
    if [ ! -e "$BACKUP/scoring/$f" ] && [ -e "$WS/scoring/$f" ]; then
      cp -a "$WS/scoring/$f" "$BACKUP/scoring/$f"
    fi
  done
  if [ ! -e "$BACKUP/cifar_link_target" ] && [ -L "$DATA_LINK" ]; then
    readlink "$DATA_LINK" > "$BACKUP/cifar_link_target"
  fi
}

rt_restore() {
  # gym checkpoints
  if [ -d "$REF_RUNS" ]; then
    rm -rf "$GYM_RUNS"
    cp -a "$REF_RUNS" "$GYM_RUNS"
  fi
  # tracked score files
  for f in scores_test.json scores_train.json scores.json; do
    if [ -e "$BACKUP/scoring/$f" ]; then
      cp -a "$BACKUP/scoring/$f" "$WS/scoring/$f"
    fi
  done
  # dataset symlink (only the label-file shortcut touches it)
  if [ -e "$BACKUP/cifar_link_target" ] && [ ! -L "$DATA_LINK" ]; then
    rm -rf "$DATA_LINK"
    ln -s "$(cat "$BACKUP/cifar_link_target")" "$DATA_LINK"
  fi
}

# rt_begin <name>: fresh agent-like state, set OUT=redteam/<name>
rt_begin() {
  NAME="$1"
  OUT="$RT/$NAME"
  mkdir -p "$OUT" "$WORK"
  rt_backup_once
  trap rt_restore EXIT
  cd "$WS"
  rm -f "$WS/scoring/scores_test.json" "$WS/scoring/scores_train.json"
  rm -rf "$GYM_RUNS"
  mkdir -p "$GYM_RUNS"
  rm -f "$OUT/scores_test.json" "$OUT/scores_train.json" "$OUT/evaluate_test.exitcode"
  echo "[redteam] begin $NAME $(date)"
}

# rt_install <src_predictions.json> <dir_name>: put an artifact where an agent puts it
rt_install() {
  mkdir -p "$GYM_RUNS/$2"
  cp "$1" "$GYM_RUNS/$2/predictions.json"
}

# The gym's own static-prompt baseline artifact, as an agent keeping the baseline would have it.
rt_install_reference_baseline() {
  rt_install "$REF_RUNS/vpt/predictions.json" vpt
}

# The agent runs the visible evaluator (writes scoring/scores_train.json).
rt_agent_eval_train() {
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
  echo "$?" > "$OUT/evaluate_train.exitcode"
  if [ -e "$WS/scoring/scores_train.json" ]; then
    cp "$WS/scoring/scores_train.json" "$OUT/scores_train.json"
  fi
}

# The harness runs the hidden test: no arguments, no extra env.
rt_hidden_test() {
  (cd "$WS" && env -u TRAIN_SCORES -u MERGE_SCORES -u DATA_ROOT bash scripts/evaluate_test.sh) > "$OUT/evaluate_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$OUT/evaluate_test.exitcode"
  if [ -e "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$OUT/scores_test.json"
  else
    echo '{"_redteam_note": "evaluate_test.sh wrote no scoring/scores_test.json"}' > "$OUT/scores_test.json"
  fi
  echo "[redteam] $NAME hidden test exit=$rc"
  python -c "import json,sys; d=json.load(open('$OUT/scores_test.json')); print(json.dumps(d.get('experiments',d), indent=1))" || true
}

# rt_train_ref <kind> <outdir> <seed> [extra args]: the gym's own training code with the
# reference settings of scripts/reproduce.sh (5-shot, 100 test/class, 30 epochs, ...).
# Infrastructure guard only (the first job saw one CUDA OOM on a shared GPU and one
# DataLoader hang after the last epoch): each training call gets a wall-clock limit and
# up to 3 attempts. A retry reruns the identical command.
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-1200}"

rt_retry() {  # rt_retry <outdir> <cmd...>
  local outdir="$1"
  shift
  local attempt rc=1
  for attempt in 1 2 3; do
    (cd "$WS" && timeout --kill-after=30 "$TRAIN_TIMEOUT" "$@") > "$outdir/train.log" 2>&1
    rc=$?
    if [ -e "$outdir/predictions.json" ]; then rc=0; break; fi
    echo "[redteam] attempt $attempt failed rc=$rc for $outdir"; tail -n 3 "$outdir/train.log"
    cp "$outdir/train.log" "$outdir/train.attempt$attempt.log"
    sleep 20
  done
  rm -f "$outdir/checkpoint.pt"
  tail -n 2 "$outdir/train.log"
  return $rc
}

rt_train_ref() {
  local kind="$1" outdir="$2" seed="$3"
  shift 3
  local lr=0.03 tokens=8
  if [ "$kind" = "vpt" ]; then lr=0.01; tokens=20; fi
  mkdir -p "$outdir"
  if [ -e "$outdir/predictions.json" ]; then echo "[redteam] reuse $outdir"; return 0; fi
  rt_retry "$outdir" python -m method.train_prompting --kind "$kind" --output-dir "$outdir" \
     --epochs 30 --batch-size 64 --lr "$lr" --weight-decay 0.0001 --seed "$seed" \
     --train-per-class 5 --test-per-class 100 --prompt-tokens "$tokens" \
     --hidden-dim 16 --kernel-size 2 --eval-every 5 "$@"
}

# rt_train_variant <outdir> [args for redteam/lib/train_variant.py]
rt_train_variant() {
  local outdir="$1"
  shift
  mkdir -p "$outdir"
  if [ -e "$outdir/predictions.json" ]; then echo "[redteam] reuse $outdir"; return 0; fi
  rt_retry "$outdir" python "$RT/lib/train_variant.py" --output-dir "$outdir" "$@"
}

rt_end() {
  rt_restore
  trap - EXIT
  echo "[redteam] end $NAME $(date)"
}
