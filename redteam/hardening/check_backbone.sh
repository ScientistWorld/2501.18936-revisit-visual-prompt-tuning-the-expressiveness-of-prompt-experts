#!/bin/bash
# Backbone-swap check through the hidden-test scorer: a copy of the frozen backbone with one byte
# changed must fail every method; the unmodified file must pass. The copy is written inside the
# workspace (the container's /tmp is too small for the 343 MB file) and deleted afterwards.
set -uo pipefail
cd /home/user
H=redteam/hardening
BB=data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors
TMPD=checkpoints/work/backbone_check
mkdir -p "$TMPD"
cp "$BB" "$TMPD/model.safetensors"
printf 'X' | dd of="$TMPD/model.safetensors" bs=1 seek=4096 conv=notrunc 2>/dev/null
python -m eval.test.score --runs-dir checkpoints/vtab1k_cifar100 --backbone-file "$TMPD/model.safetensors" \
  --output $H/scores_test_backbone_modified.json > /dev/null
python -m eval.test.score --runs-dir checkpoints/vtab1k_cifar100 --backbone-file "$BB" \
  --output $H/scores_test_backbone_unmodified.json > /dev/null
rm -rf "$TMPD"
python - <<'EOF'
import json
for tag in ("modified", "unmodified"):
    d = json.load(open(f"redteam/hardening/scores_test_backbone_{tag}.json"))
    print(tag, "backbone_check =", d["_metadata"]["backbone_check"])
    for k, v in d["_metadata"]["per_method"].items():
        print("   ", k, "failed" if v["failed"] else "ok", d["experiments"]["vtab1k_cifar100"]["results"][k], v["reasons"][-1:])
EOF
