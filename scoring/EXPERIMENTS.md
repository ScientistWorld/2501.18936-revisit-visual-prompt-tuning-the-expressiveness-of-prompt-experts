# Experiment Overview

## vtab1k_cifar100

Establishes how much accuracy a parameter-efficient adaptation of a frozen, ImageNet-21k
pretrained ViT-B/16 reaches on a 100-class task when only 1,000 labelled training images are
available (VTAB-1k CIFAR-100), and whether that accuracy is bought without storing more
task-specific parameters than a standard static-prompt baseline.

- **Benefit (ranked):** top-1 accuracy on the 10,000 CIFAR-100 test images, mean of 3
  independent training runs.
- **Constraint (pass/fail):** the stored task-specific state of each run must hold at most 0.20%
  of the backbone's parameter count (171,597 values), the size of the static-prompt baseline.
  Runs over the budget, runs that train on anything beyond the 1,000 training images, and runs
  that use the test images are scored as failed.

Reference points on the hidden test: a head-only linear probe 66.6%, static deep prompts 77.3%,
the paper's method 81.4%. The paper reports 63.4 / 78.8 / 80.8 on the same task.
