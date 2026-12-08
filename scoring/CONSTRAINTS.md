# Scientist Constraints

## Model

Use the provided frozen backbone, timm `vit_base_patch16_224` with the supervised ImageNet-21k
weights in `data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors` (85,798,656
parameters, no head). Its weights must not change: no fine-tuning, no replacement by another
checkpoint or a modified copy, no additional pretrained networks. The scorer checks the file's
SHA-256; a modified file fails every method.

## Trainable state

Everything trained or learned for the task (prompts, generators, adapters, normalisation
parameters, the classification head, any stored statistics) is task-specific state. Each of
the 3 runs must store **all** of it in `run{i}_trainable.safetensors`, and it must hold at most
**171,597 values** (0.20% of the backbone, the static deep-prompt baseline's size). An ensemble
of several models counts the state of every member.

## Data

- Train only on the 1,000 labelled images `train800` + `val200` (10 per class). No other
  labelled or unlabelled images, no external datasets, no generated labels.
- The 5,000 `dev` images are for evaluation and model selection only. Do not train on them;
  a dev accuracy more than 3 points above test accuracy fails the run.
- The 10,000 `test` images may only be passed through the final model to produce predictions.
  Do not train, adapt, or select on them, and do not use their labels from any source; a test
  accuracy more than 1.5 points above dev accuracy, or above 90%, fails the run. Dev and test
  predictions must come from the same model.
- Keep the preprocessing in `data/cifar100_vtab1k.py` for evaluation (32x32 -> 224 resize,
  ImageNet normalisation). Training-time augmentation and test-time transformations of a single
  image are allowed.

## Evaluation

Write `checkpoints/vtab1k_cifar100/<method>/predictions.json` with exactly 3 independent runs
and the matching state files (format in `briefing/evaluation.md`). Do not modify `eval/` or
make it import `method/`.

## Compliance Checklist

- [ ] Backbone file unchanged and frozen; no other pretrained model used
- [ ] Training used only `train800` + `val200`
- [ ] `dev` used only for evaluation/selection; `test` used only for final predictions
- [ ] Each run's complete task-specific state is stored, at most 171,597 values
- [ ] 3 independent runs in `predictions.json`
- [ ] `scripts/evaluate_train.sh` scores the method without errors
