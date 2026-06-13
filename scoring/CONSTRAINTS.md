# Scientist Constraints

## Model

Use the provided `deit_tiny_patch16_224.fb_in1k` pretrained backbone loaded from `data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors`. The backbone must remain frozen during target-task training. The paper studies parameter-efficient adaptation, so improving scores by switching to a larger or more strongly pretrained backbone is out of scope.

## Data

Use only the CIFAR-100 data prepared by `scripts/download.sh` and the stratified train/test subset sizes selected by the run scripts. Do not add external labeled images, auxiliary datasets, or generated labels. The held-out test split must not be used for training or hyperparameter selection.

## Evaluation

Write prediction artifacts in the same format consumed by `scripts/evaluate.sh`. Report benefit, robustness, and constraint metrics: accuracy, balanced accuracy, low-quartile class accuracy, class-accuracy standard deviation, tuned parameter percentage, and trainable parameter count. Do not modify `eval/` to import or special-case a candidate method.

## Compliance Checklist

- [ ] Backbone is `deit_tiny_patch16_224.fb_in1k`
- [ ] Backbone parameters are frozen during adaptation
- [ ] CIFAR-100 split and preprocessing are unchanged
- [ ] No external labeled training data is used
- [ ] `scripts/evaluate.sh` runs without importing from `method/`
- [ ] Scores include accuracy, class-balance, and trainable-parameter metrics
