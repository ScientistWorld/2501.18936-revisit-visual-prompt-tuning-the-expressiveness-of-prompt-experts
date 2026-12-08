# Evaluation Targets

## Primary: vtab1k_cifar100

Tests whether a parameter-efficient adaptation method for a frozen ViT-B/16 (supervised
ImageNet-21k) improves held-out CIFAR-100 accuracy over static visual prompt tuning when both
use the same 1,000 labelled training images (VTAB-1k) and the method stores no more
task-specific parameters than static prompt tuning does.

- **Benefit metric**: `accuracy` (higher is better, coefficient 1.0): top-1 accuracy on the
  10,000 CIFAR-100 test images, mean of 3 runs. Paper: VPT-Deep 78.8, VAPT 80.8. Gym reference:
  VPT-Deep 77.13, VAPT 81.02.
- **Constraint metric**: `tuned_percent` (lower is better, coefficient 0, hard budget): stored
  task-specific values / backbone parameters. Must be at most 0.20% (171,597 values, the paper's
  VPT-Deep Tuned/Total on this task); over the budget the run is failed. Paper: VPT-Deep 0.20,
  VAPT 0.15. Gym reference: VPT-Deep 0.197, VAPT 0.154.
- **Validity checks** (failed run when violated): exactly 3 runs; accuracy in [50, 90];
  dev accuracy - test accuracy in [-1.5, 3] points; finite, non-empty stored state; unmodified backbone.
- **How to run**: `bash scripts/reproduce.sh` (baselines + method, scored on the dev images),
  then `bash scripts/evaluate_test.sh` for the hidden test.
