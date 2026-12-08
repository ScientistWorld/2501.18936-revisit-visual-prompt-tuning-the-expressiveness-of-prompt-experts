#!/bin/bash
# Compute-job entry point. This job (CPU): the backbone-swap check through the hidden-test scorer
# (a one-byte-modified copy of the frozen backbone must fail every method).
# After the job this file is restored to the plain end-to-end reproduction.
set -euo pipefail
cd /home/user
bash redteam/hardening/check_backbone.sh
