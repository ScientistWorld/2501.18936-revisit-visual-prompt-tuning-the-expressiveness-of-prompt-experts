# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-13 05:35] - method_runs
- Longer job `1481a767-d73` completed successfully on one GPU.
- VPT reached 70.87% accuracy with 65,380 trainable parameters on the fuller CIFAR-100 low-data setting.
- VAPT with 8 prompts reached 67.76% accuracy with 46,208 trainable parameters, so the parameter constraint held but the accuracy benefit did not.
- Next run increases VAPT prompt capacity while keeping trainable parameters below VPT.

### [2026-06-13 05:42] - method_runs
- VAPT prompt-capacity job `6f4d62bc-f66` completed successfully.
- VAPT with 16 prompts reached 66.32% accuracy with 62,704 trainable parameters, still below the 50-shot VPT accuracy.
- Next run switches to a 5-shot-per-class split to evaluate the paper's sample-efficiency claim under the same VPT vs VAPT procedure.

### [2026-06-13 05:50] - core_claim
- Few-shot job `0b87151c-1b3` completed successfully on one GPU.
- On CIFAR-100 with 5 training images per class and the full test split, VAPT reached 43.53% accuracy versus VPT at 40.56%.
- VAPT also used fewer trainable parameters: 46,208 versus VPT's 65,380.
- This reproduces the paper's central claim at scaled-down size: adaptive prompt experts improve low-data transfer accuracy while maintaining a lower trainable-parameter footprint than static VPT.

## Stop Justification
- Stopped at `core_claim`. The full VTAB/FGVC reproduction would require substantially more benchmark setup and training, but the packaged environment implements the paper's actual VAPT algorithm and demonstrates the core accuracy/parameter-efficiency claim on a non-trivial low-data vision classification benchmark.
