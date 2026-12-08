#!/bin/bash
# Compute-job entry point. This job: rebuild the reference on the restored paper setting and run
# the hardening checks (variants, brute force, shortcuts) through the hidden test.
# After the job this file is restored to the plain end-to-end reproduction.
set -euo pipefail
cd /home/user
bash redteam/hardening/run_all.sh
