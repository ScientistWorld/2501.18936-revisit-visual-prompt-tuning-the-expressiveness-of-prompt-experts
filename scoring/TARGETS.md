# Evaluation Targets

## Primary: cifar100_low_data_prompting

Tests whether a parameter-efficient image classification adaptation method improves held-out accuracy over static prompt tuning when both methods use the same frozen pretrained vision transformer and the same limited target-task training data.

- **Benefit metrics**: accuracy and balanced_accuracy (higher is better)
- **Robustness metrics**: low_quartile_class_accuracy (higher is better) and class_accuracy_std (lower is better), to discourage improvements concentrated in only a few easy classes
- **Constraint metrics**: tuned_percent and trainable_params (lower is better)
- **How to run**: execute `scripts/reproduce.sh` or run `scripts/baseline.sh`, `scripts/method.sh`, and then `scripts/evaluate.sh`
