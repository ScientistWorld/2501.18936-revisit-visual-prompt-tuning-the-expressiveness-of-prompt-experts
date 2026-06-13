# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-13 05:10] - none
- Read the paper and extracted the VAPT architecture, training protocol, and main VPT comparison.
- Implemented a compact VPT/VAPT reproduction for a scaled CIFAR-100 low-data benchmark.
- Prepared a smoke-test job; no method execution result has returned yet.

### [2026-06-13 05:25] - method_runs
- Smoke-test job `8342e943-3c8` completed successfully on one GPU.
- The VPT baseline and VAPT method both trained end-to-end and wrote prediction artifacts.
- `scripts/evaluate.sh` produced `scoring/scores.json` from those artifacts without importing from `method/`.
- Smoke-test scores: VPT 6.2% accuracy with 1.17% tuned parameters; VAPT 57.0% accuracy with 0.83% tuned parameters.

## Stop Justification
- Not stopped.
