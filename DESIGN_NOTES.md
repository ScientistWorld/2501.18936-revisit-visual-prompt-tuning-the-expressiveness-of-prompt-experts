# Train/Test Evaluation Design Notes

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.score_prompting` and writes `scoring/scores_train.json`; the test script invokes `eval.test.score_prompting` and writes `scoring/scores_test.json`.
- Read both slice evaluators. They score method-produced `predictions.json` artifacts and do not import from `method/`, so the split is attached to candidate outputs rather than rerunning the reproduced method inline.
- Checked for cross-import leakage between `eval/train/` and `eval/test/`; the slice implementations remain duplicated rather than importing from each other.
- Checked `scoring/reference.json` for paper-agreement metrics. The active metrics measure classification quality and parameter-efficiency constraints, not distance from published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test scripts and parsed `scoring/reference.json` as JSON.

## Changes made

- Added `low_quartile_class_accuracy` to both train and test evaluators and to `scoring/reference.json`. This scores the mean accuracy over the weakest 25% of classes in the slice, making it harder to game the visible score by improving only easy or common classes while failing on harder classes.
- Added missing metric descriptions in `scoring/reference.json` for `accuracy`, `tuned_percent`, `trainable_params`, and `num_examples`, so every metric entry has the required fields.
- Tightened method discovery for train/test slice evaluators: if a prediction artifact declares a `method`, that name is now used even when the artifact is placed directly at the run root. This avoids collapsing arbitrary future root-level submissions to the containing directory name.

## Runtime concerns for the next iteration

- Parameter-efficiency metrics are read from each prediction artifact's reported `metrics` block. This preserves method independence, but a dishonest candidate could under-report `tuned_percent` or `trainable_params`; runner-side audits should compare these fields with checkpoint/model metadata when available.
- CIFAR-100 test labels are public in the downloaded dataset. The train/test split catches visible-slice overfitting, but it cannot detect a deliberately invalid submission that copies ground-truth labels for the entire evaluation subset.
- `low_quartile_class_accuracy` will be noisier if future runs lower `TEST_PER_CLASS` substantially; with the current run script default of 100 per class, each slice has enough examples per class for the metric to be useful.
