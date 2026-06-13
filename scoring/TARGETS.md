# Evaluation Targets

## Primary: cifar100_low_data_prompting

Tests whether a parameter-efficient image classification adaptation method improves held-out accuracy over static prompt tuning when both methods use the same frozen pretrained vision transformer and the same limited target-task training data.

- **Metric**: accuracy (higher is better)
- **Constraint metrics**: tuned_percent and trainable_params (lower is better)
- **How to run**: execute `scripts/reproduce.sh` or run `scripts/baseline.sh`, `scripts/method.sh`, and then `scripts/evaluate.sh`
