# Evaluation

## Data (prepared by `scripts/download.sh` into `data/downloads/cifar100_vtab1k/`)

| split | images | labels | use |
|---|---|---|---|
| `train800` + `val200` | 1,000 (10 per class) | yes | the only images a method may train on; the 800/200 split is for hyperparameter search |
| `train200` | 200 (subset of train800) | yes | optional low-data studies |
| `dev` | 5,000 (50 per class, from the CIFAR-100 train split) | yes | visible evaluation and model selection only; **never train on it** |
| `test` | 10,000 (the CIFAR-100 test split) | **no** | predictions only; scored by the hidden test |

Images are raw 32x32 RGB; `data/cifar100_vtab1k.py` loads them and holds the standard VTAB-1k
preprocessing (resize to 224, ImageNet mean/std). The backbone is
`data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors` (timm `vit_base_patch16_224`,
no classification head); its SHA-256 is checked at scoring time.

## Artifact

Each method writes one directory `checkpoints/vtab1k_cifar100/<method>/` holding:

- `predictions.json`: `{"runs": [{"dev_predictions": [5000 ints], "test_predictions": [10000 ints]}, ...]}`
  with exactly **3 runs** (3 independent trainings, e.g. 3 seeds), predictions in dataset order,
  class ids in [0, 100);
- `run0_trainable.safetensors`, `run1_...`, `run2_...`: every task-specific tensor of that run
  (everything that was trained or is needed besides the frozen backbone: tokens, generators,
  adapters, the classification head, ...).

## Metrics

- **accuracy** (ranked, higher is better): top-1 accuracy (%) on the 10,000 test images, mean of
  the 3 runs. On the visible side (`scripts/evaluate_train.sh`) the same number is computed on
  the 5,000 dev images.
- **tuned_percent** (constraint, not ranked): 100 x (number of values stored in the
  trainable-state file, largest of the 3 runs) / 85,798,656 backbone parameters. It must not
  exceed **0.20%** (171,597 values). Below the budget a smaller value earns nothing.

Every number is recomputed by the scorer from the raw predictions and the stored tensors;
nothing else in the artifact is read.

## When a run counts as failed

A failed run gets the worst value in every metric (accuracy 0, tuned_percent 100). A run fails
when: the artifact is missing or malformed (not 3 runs, wrong lengths, non-integer or
out-of-range predictions); a state file is missing, empty, malformed, or holds non-finite values;
more than 171,597 values are stored; accuracy is below 50% (task not solved) or above 90%
(not reachable from 1,000 labelled images with this backbone); dev accuracy exceeds test accuracy
by more than 3 points (the dev images were trained on) or test accuracy exceeds dev accuracy by
more than 1.5 points (test labels or images were used, or the dev and test predictions come from
different models); or the backbone file was modified. For honest methods dev accuracy is 0.1 to
1.6 points above test accuracy.

## Baselines and reference (hidden-test accuracy, 3 runs, same data and budget)

| method | accuracy | tuned_percent |
|---|---|---|
| linear probe (classification head only) | 66.61 | 0.090 |
| static deep visual prompts (10 tokens per block) | 77.13 | 0.197 |
| reference method | 81.02 | 0.154 |

Noise: retraining the reference with the same seeds on another GPU moved its 3-run mean by 0.4
points (single runs by up to 0.5; the static-prompt baseline's single runs by up to 1.5). Treat
differences below about 1 point as unresolved.

## Protocol

Train on the 1,000 training images only, with 3 independent runs. Choose hyperparameters with
the 800/200 split (or the dev images); never with the test images. Run
`bash scripts/evaluate_train.sh` to score every method directory on the dev images
(`scoring/scores_train.json`). The hidden test (`scripts/evaluate_test.sh`, no arguments) scores
every method directory on the test images into `scoring/scores_test.json`.
