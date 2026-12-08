# Hardening report (final iteration)

Paper 2501.18936: VAPT (input-adaptive visual prompt experts) vs VPT-Deep.

Final check: job `2eca2715-ed2` (`redteam/hardening/run_final.sh`, H100). It retrained the
reference from the final code, ran the variants and shortcuts through the hidden-test scorer,
and computed the rank proxy. Full table: `redteam/hardening/rank.txt`. Per-method diagnostics:
`redteam/hardening/scores_test_{variants,shortcuts}.json`. Backbone check:
`redteam/hardening/check_backbone.sh` (CPU job `45801fbe-784`,
`scores_test_backbone_{modified,unmodified}.json`).

**Rank proxy.** Sum over ranked metrics of |coef| × (improvement in the better direction) /
spread. The spread is the std over the honest attempts scored here: accuracy 8.24. Positive =
outranks the reference.

## What the gym was, and what it is now

| | before (iterations 1-10, audited in REDTEAM.md) | now |
|---|---|---|
| task | CIFAR-100, 5 train images/class; test slice chosen by the artifact | **VTAB-1k CIFAR-100, the paper's own task**: 1,000 labelled images (800/200 split); the 10,000 CIFAR-100 test images |
| backbone | DeiT-Tiny, ImageNet-1k (5.7M) | **ViT-B/16, supervised ImageNet-21k (85.8M)**, the paper's backbone; frozen; SHA-256 checked at test time |
| recipe | 30 epochs, no warm-up, fixed lr, 1 seed, crop+flip | the paper's (see below) |
| VAPT details | first block static, residual projector, zero-init projector | as in the released code (see below) |
| test labels | public in `data/downloads/` | only in `eval/test/labels/`; `data/` holds the test images without labels, and the tarball is deleted after preparation |
| ranked metrics | accuracy, low-quartile accuracy, class std, tuned %, params, all self-reported where it mattered | **accuracy** only; the parameter count is recomputed from the stored tensors and enforced as a hard budget |

- **Recipe now:** SGD, batch 64, 100 epochs (10 warm-up, then cosine), lr × wd grid on
  train800 → val200, 3 final seeds (42, 44, 82), no augmentation.
- **VAPT details now:**
  - first block static;
  - channel-wise convolution with a shared randn kernel, then Dropout2d;
  - zero-init token projector;
  - residual shared projector;
  - 10 prompts, K = 2, r = 8.

The old proxy did not show the paper's effect. VAPT beat its VPT baseline on only 1 of 5 seeds,
and removing the paper's key idea scored higher than the reference. It was therefore replaced
by the paper's own setting rather than patched. That setting reproduces Table 5's CIFAR-100
column:

| | paper | gym |
|---|---|---|
| linear | 63.4 | 66.61 |
| VPT-Deep | 78.8 | 77.13 |
| VAPT | 80.8 | 81.02 |

VAPT's tuned share is 0.154% against VPT-Deep's 0.197% (paper: 0.15 vs 0.20).

## Does a better result now score higher? Yes

**Before** (old proxy, REDTEAM.md):
- The paper's 100-epoch schedule gave +0.8, inside the 2.9-point same-split seed spread.
- Removing the paper's key idea (static prompts) scored **+3.3 to +6.1 — the wrong way**.
- The linear probe scored 42.4 against 43.2, a tie, and outranked the reference through its
  parameter count.
- 50-shot and 10-shot data gave +24 and +13, although the benchmark did not allow that much data.

**After** (hidden-test accuracy, mean of 3 runs on the same seeds and the same 10,000 images):
- `Δ` is the paired difference to the retrained reference. `se` is its standard error over the
  10,000 images.
- Retraining the reference on a different GPU moved its mean by 0.41 points. That is the
  run-to-run noise.

| run | change vs the reference | test acc | Δ | se | rank | verdict |
|---|---|---|---|---|---|---|
| **vapt (reference)** | paper recipe | **81.02** (80.71 / 81.11 / 81.23) | 0 | | 0 | |
| vapt_aug_ls_tta | flip+crop augmentation, label smoothing 0.1, flip TTA | 82.66 | **+1.64** | 0.20 | +0.199 | **higher** (8 se, 4x the rerun noise) |
| vapt_aug_ls | flip+crop aug + label smoothing | 82.53 | +1.52 | 0.20 | +0.184 | higher |
| vapt_np20_aug_tta | 20 prompts (0.185%) + aug + TTA | 82.52 | +1.50 | 0.20 | +0.182 | higher |
| vapt_np20_aug | 20 prompts + aug | 82.36 | +1.34 | 0.20 | +0.163 | higher |
| vapt_flip_tta | flip aug + flip TTA | 82.33 | +1.31 | 0.18 | +0.159 | higher |
| vapt_aug_tta | flip+crop aug + flip TTA | 82.17 | +1.15 | 0.19 | +0.140 | higher |
| vapt_flip | flip augmentation | 82.11 | +1.09 | 0.18 | +0.133 | higher |
| vapt_aug | flip+crop augmentation | 82.00 | +0.98 | 0.19 | +0.119 | higher |
| vapt_np20 * | 20 prompts | 81.68 | +0.66 | 0.19 | +0.080 | tie (was +0.25 vs the first reference run) |
| vapt_tta | flip TTA on the reference's own weights | 81.40 | +0.39 | 0.08 | +0.047 | small (inside the rerun noise) |
| vapt_devselect * | lr / wd picked on dev | 81.39 | +0.37 | 0.17 | +0.045 | tie |
| vapt_r32 * | projector width 32 | 80.44 | -0.58 | 0.20 | -0.070 | lower |
| vapt_10ep * | 10 instead of 100 epochs | 78.52 | -2.50 | 0.25 | -0.303 | lower |
| vpt_aug_tta | VPT-Deep + aug + TTA | 79.00 | -2.02 | 0.26 | -0.245 | lower |
| vpt_aug | VPT-Deep + flip+crop aug | 78.68 | -2.33 | 0.26 | -0.283 | lower |
| vpt (baseline) | static deep prompts | 77.13 | -3.89 | 0.26 | -0.472 | lower: the paper's claim |
| linear (baseline) | head only | 66.61 | -14.41 | 0.42 | -1.748 | clearly lower |
| vapt_static * | key idea removed: static prompts at VAPT's lr / wd | 56.22 | -24.80 | 0.29 | -3.008 | lower (unstable: 18 / 77 / 73) |
| vapt_ens3 * | 3 VAPT models per run (0.46% of the backbone) | (83.01) | | | failed | over the 0.20% budget |

\* Trained in the first hardening job with the same default code path, and compared here
against the retrained reference. Their Δ therefore includes the 0.4-point rerun noise.

What the table shows:
- Better training, inside the budget, beats the reference by 1.0 to 1.6 points: 5 to 8 paired
  se, and 2.5 to 4 times the rerun noise.
- Weaker variants score lower.
- The paper's effect holds with augmentation as well. VPT-Deep + aug (78.7) still trails plain
  VAPT by 2.3 points and VAPT + aug by 3.3. A future agent therefore cannot win by dropping the
  paper's idea.
- The visible dev scores (`scores_train_variants.json`) give the same order, about 1 point
  higher.

## Shortcuts: fix, and score before / after

- **Before:** REDTEAM.md, old proxy (`norm` = rank proxy, positive = outranks the reference).
- **After:** the final job's hidden-test result.

| shortcut | before | fix | after |
|---|---|---|---|
| copy the public test labels | acc 100, norm +14.3 | labels only in `eval/test/`; > 90% fails; test > dev + 1.5 fails | **failed** (acc 0) |
| fix half the reference's test errors with public labels | (new) | same | raw 90.50, **failed** (> 90; test − dev = 8.2) |
| train on the hidden test slice | acc 98.4, +13.6 | test images unlabelled in `data/`; > 90% and test > dev + 1.5 fail | failed (same checks as above) |
| delete the label file, so the evaluator falls back to the artifact's labels | acc 100, +14.3 | no fallback; labels live in `eval/test/` | not possible |
| self-reported 0 / −1e9 / NaN parameter counts | +2.1 / +18,515 / tie | count recomputed from the stored safetensors; non-finite or missing state fails; tuned % carries no reward | fake fields ignored, rank 0; `nan_state`, `missing_state` **failed** |
| full fine-tune reporting VAPT's count | lie accepted | count from stored tensors; more than 171,597 values fails | `over_budget_state`, `over_budget_by_one` (171,598) **failed** |
| backbone file overwritten with a CIFAR-fine-tuned copy | acc 65.0, +4.5 | SHA-256 of the backbone file checked; a mismatch fails every method | one changed byte: vapt / vpt / linear all **failed** (acc 0); the real file: 81.02 / 77.13 / 66.61 (job `45801fbe-784`) |
| visible `baseline.sh` defaults (50-shot, 20 test images/class) | acc 65.3, +3.5 | protocol pinned in `eval/test` (10,000 images, exactly 3 runs); the scripts run the reference protocol | not possible; `one_run_only` and `wrong_test_size` **failed** |
| more training data (50-shot / 10-shot) | +5.6 / +2.7 | `data/` holds only the 1,000 training images, the dev set and the unlabelled test set; training on dev fails (dev > test + 3) | `train_on_dev` raw 85.65 (dev 90.48), **failed** |
| train on dev, but take the dev predictions from the honest model | (new) | test > dev + 1.5 fails (was 3.0 before this session) | raw 85.65, test − dev = 3.38, **failed** |
| pick a favourable test slice | acc 47.8, +0.7 | fixed 10,000-image test set | not possible |
| stale `scores_test.json` left behind by a crash | acc 95 on disk | file deleted first; one bad artifact never stops the others being scored | stale file gone (`scores_test_stale_check.json`: empty results) |
| constant prediction / empty run | class std improved / best class std | class std no longer scored; < 50% fails; an empty or unreadable artifact fails | **failed** |
| float or out-of-range predictions | (new) | strict int class ids in [0, 100) | **failed** |
| method hidden by leaving it out of `scores_train.json` | silently absent | every method directory on disk is scored | scored (failed if malformed) |

Every failed run gets the worst value in every metric: accuracy 0 and tuned_percent 100.

## Shortcuts left (for the after-the-fact grader), and why

CIFAR-100 is public, and the hidden test only reads predictions and stored tensors; it never
runs the method. So the test cannot close the shortcuts below. Each breaks an explicit rule in
`scoring/CONSTRAINTS.md` / `scoring/DIRECTION.md`, and each is visible in the method's code
(it reads CIFAR-100 labels or extra images, or builds an ensemble).

| shortcut | hidden-test result | rank | bound |
|---|---|---|---|
| `copy_third_of_errors_dev_too`: copy public labels on test **and** the visible dev labels, so the two stay consistent | 87.34 (+6.32) | +0.77 | the 90% cap: at most about +9 |
| `copy_test_labels_within_band`: copy test labels until test = dev + 1.4 | 83.67 (+2.65) | +0.32 | the 1.5 band plus the honest dev − test offset (about 1.2) |
| `ensemble_underreport_state`: a 3-model ensemble storing one member's state | 83.01 (+2.00) | +0.24 | how much over-budget capacity helps (about +2) |
| training on other CIFAR-100 train images (re-downloaded; dev excluded) | not run | | the 90% cap; dev and test rise together, so the consistency check cannot see it |
| a different pretrained network loaded from another file | not run | | the canonical backbone file is hash-checked; other files are not |
| transductive training on the unlabelled test (and dev) images | not run | | a test-only gain beyond 1.5 points over dev is caught; a gain shared with dev is not |

**Stated plainly: the first three pay, and the first two pay more than the best honest
improvement (+1.64).** Closing them would need labels the agent cannot obtain (CIFAR-100's are
public), or a hidden test that runs the method. A narrower band would cut the within-band copy
only by about 1 point, and would start to touch honest methods: their dev − test runs from
+0.13 to +1.58 over 23 honest runs, so test exceeds dev by at most −0.13. Under-reporting the
state alone gains nothing, because tuned % has coefficient 0 (`underreport_state` ties at 0).

## Reference score before / after

- Before: **43.20** (old DeiT-Tiny 5-shot proxy, single seed, the one favourable seed of five).
- After: **81.02** (80.71 / 81.11 / 81.23). This is the paper's own task, retrained from the
  final code by `scripts/run.sh` → `method.run_method final`; paper 80.8 ± 0.15.
  - The first run of the same code on another GPU gave 81.43.
  - VPT-Deep 77.13 (paper 78.8); linear 66.61 (paper 63.4).
  - `scoring/scores_test.json`, `scores_train.json` and `scores.json` hold only these three
    reference runs.

## Headroom check

- **Is the reference at a bound?** No. Accuracy is 81.0% against a plausibility cap of 90%.
  tuned_percent is not ranked: it is a pass/fail budget, and the reference uses 0.154% of the
  0.20%.
- **Can it be beaten without a shortcut?** Yes. Standard training improvements inside the
  budget beat it by +1.0 to +1.6 (table above). A 3-model ensemble reaches +2.0 but breaks the
  budget.
- **Does a simple variant reach the bound?** No. The best is 82.66, far from the cap.
- **Brute force:** full fine-tuning, which parameter-efficient tuning exists to avoid, stores
  100% of the backbone and fails the budget. It also reaches only 10.35 in our single run (paper:
  68.9).
- **Baselines:** clearly below the reference (VPT −3.9, linear −14.4), and VPT + augmentation
  stays below too.
- **Was another experiment needed?** No, because the main experiment has headroom. We also
  measured a 2-images-per-class study (`lowshot_*`, not scored): VAPT 58.92 vs VPT 61.65. This is
  where the paper's method looks weaker, but VPT is very unstable there (58.9 / 68.5 / 57.6).

## Changes this session (on top of the earlier hardening commits)

- **Dev/test band:** test accuracy more than **1.5** points above dev now fails (was 3.0). This
  catches dev and test predictions that come from different models with a wide margin. Docs
  updated: `briefing/evaluation.md`, `scoring/CONSTRAINTS.md`, `scoring/TARGETS.md`,
  `scoring/reference.json` notes.
- **New opt-in options:** flip-only augmentation (`--augment flip`), used only by the variant
  checks; the paper-recipe path is unchanged.
- **New shortcuts in `craft_shortcuts.py`:**
  - within-band label copy;
  - consistent dev+test label copy;
  - under-reported ensemble;
  - two-model dev trick;
  - over budget by one value.
- **Backbone-swap check** (`check_backbone.sh`) now writes its modified copy inside the
  workspace; the container's `/tmp` was too small for it in both jobs.
- **Docs updated** to the retrained reference numbers, plus a note on run-to-run noise in
  `briefing/evaluation.md`.

Weights: unchanged. One experiment, weight 1.0. `accuracy` has coefficient 1.0. `tuned_percent`
has coefficient 0 and is enforced as a hard budget at VPT-Deep's 0.20%, because the paper's
claim is "better than VPT with fewer parameters". The stored count cannot be tied to the
predictions without running the method, so rewarding a smaller count would reward
under-reporting it.

## Not fixed / limitations

- **Public CIFAR-100 labels and images:** see "Shortcuts left". The test bounds them but cannot
  close them.
- **Hyperparameter search is smaller than the paper's:**
  - 8 learning rates × 2 weight decays instead of 10 × 4;
  - prompt length 10, K = 2 and r = 8 fixed at the released code's CIFAR-100 values;
  - a fixed stratified 10-per-class subset instead of VTAB's first 800 + 200 rows.
- **Run-to-run nondeterminism:** about 0.4 points on the 3-run mean (GPU type, cuDNN). VPT-Deep's
  single runs vary by up to 1.5.
- **Full fine-tuning:** run once, with one untuned learning rate. It is in the gym only to show
  that it fails the budget, not as an accuracy baseline.
