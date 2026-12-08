#!/bin/bash
# Compute-job entry point. This job: retrain the reference from the final code and run the
# hardening checks (better variants, over-budget ensemble, shortcuts) through the hidden test.
# After the job this file is restored to the plain end-to-end reproduction.
set -euo pipefail
cd /home/user
bash redteam/hardening/run_final.sh
