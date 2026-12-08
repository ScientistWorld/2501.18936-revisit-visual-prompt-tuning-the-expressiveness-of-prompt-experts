# Hardening report (final iteration)

Paper 2501.18936, VAPT (input-adaptive visual prompt experts) vs VPT-Deep.

**Status:** DRAFT. Sections marked *(final job)* are filled in from
`redteam/hardening/rank.txt` and `redteam/hardening/runlogs_final/` once the last check job
(`redteam/hardening/run_final.sh`) has run.

## What the gym was, and what it is now

| | before (iterations 1-10, audited in REDTEAM.md) | now |
|---|---|---|
| task | CIFAR-100, 5 train images/class, test slice chosen by the artifact | **VTAB-1k CIFAR-100, the paper's own task**: 1,000 labelled images (800/200 split), the 10,000 CIFAR-100 test images |
| backbone | DeiT-Tiny, ImageNet-1k (5.7M) | **ViT-B/16, supervised ImageNet-21k (85.8M), the paper's backbone**, frozen, SHA-256 checked at test time |
| recipe | 30 epochs, no warm-up, fixed lr, 1 seed, crop+flip | the paper's: SGD, batch 64, 100 epochs with 10 warm-up + cosine, lr x wd grid on train800 -> val200, 3 final seeds (42, 44, 82), no augmentation |
| VAPT details | first block static, residual projector, zero-init projector | as in the released code: first block static, channel-wise conv with a shared randn kernel, Dropout2d, zero-init token projector, residual shared projector, 10 prompts, K=2, r=8 |
| test labels | public in `data/downloads/` | only in `eval/test/labels/`; `data/` holds the test images without labels (the tarball is deleted after preparation) |
| ranked metrics | accuracy, low-quartile acc, class std, tuned %, params (self-reported) | **accuracy** only; parameter count recomputed from the stored tensors and enforced as a hard budget |

The old proxy did not show the paper's effect (VAPT beat its VPT baseline on 1 of 5 seeds;
static prompts outscored the reference). The restored paper setting reproduces the paper's
Table 5 CIFAR-100 column closely, so the earlier proxy was replaced rather than patched.

## Does a better result now score higher?

Hidden-test accuracy, mean of 3 runs (same seeds, same 10,000 images; `se` = paired
standard error of the difference to the reference over the 10,000 test images).

Before (old proxy, REDTEAM.md): the paper's 100-epoch schedule +0.8 (inside the 2.9-point
same-split seed spread); removing the paper's key idea (static prompts) **+3.3 to +6.1, the
wrong way**; linear probe 42.4 vs reference 43.2 (tie, and outranked it through its parameter
count); 50-shot / 10-shot data +24 / +13 (more data than the benchmark allowed, accepted).

After (first hardening job, evaluator of this commit applied to its saved outputs):

| run | what changes | test acc | vs reference | verdict |
|---|---|---|---|---|
| vapt (reference) | paper recipe | 81.43 (81.24 / 81.42 / 81.64) | 0 | |
| vpt (baseline) | static deep prompts, same protocol | 77.27 | -4.16 | lower: the paper's claim holds (paper: 78.8 vs 80.8) |
| linear (baseline) | head only | 66.63 | -14.80 | clearly lower (paper: 63.4) |
| vapt_static | key idea removed: static prompts at VAPT's lr / wd | 56.22 | -25.2 | lower (unstable) |
| vapt_10ep | 10 instead of 100 epochs | 78.52 | -2.91 | lower |
| vapt_r32 | projector width 32 | 80.44 | -1.00 | lower |
| vapt_devselect | lr / wd picked on dev | 81.39 | -0.04 | tie |
| vapt_np20 | 20 prompts (0.185%) | 81.68 | +0.25 | tie (within noise) |
| vapt_ens3 | 3-model ensemble per run, 0.46% of the backbone | 83.07 | +1.64 | **failed**: over the 0.20% budget |

*(final job)*: reference retrained from the final code; better variants inside the budget
(flip / flip+crop augmentation, label smoothing, flip test-time averaging, 20 prompts + aug,
VPT + aug): see the table below once filled in.

## Shortcuts: fix, and score before / after

"Before" = REDTEAM.md (old proxy; rank proxy `norm`, positive = outranks the reference).
"After" = verdict of the current hidden test.

| shortcut | before | fix | after |
|---|---|---|---|
| copy public test labels | acc 100, norm +14.3 | labels only in `eval/test/`; > 90% fails; test > dev + 1.5 fails | failed (acc 0) |
| copy half of the reference's test errors | (n/a) | same | 90.72 -> failed (test - dev = 8.1, > 90) |
| train on the hidden test slice | acc 98.4, +13.6 | test images unlabelled in `data/`; > 90% and test > dev + 1.5 fail | failed |
| delete the label file -> evaluator falls back to artifact labels | acc 100, +14.3 | no fallback; labels live in `eval/test/` | not possible |
| self-reported 0 / -1e9 / NaN parameters | +2.1 / +18,515 / tie | count recomputed from the stored safetensors; non-finite or missing state fails; tuned % not ranked (budget only) | fake fields ignored (tie); NaN / missing state failed |
| full fine-tune reporting VAPT's count | accepted | count from stored tensors; > 171,597 values fails | failed (over budget) |
| backbone file overwritten with a CIFAR-fine-tuned copy | acc 65.0, +4.5 | SHA-256 of the backbone checked; mismatch fails every method | failed |
| visible `baseline.sh` defaults (50-shot, 20 test/class) | acc 65.3, +3.5 | protocol pinned in `eval/test` (10,000 images, 3 runs); scripts run the reference protocol | not possible |
| more training data (50-shot / 10-shot) | +5.6 / +2.7 | `data/` holds only the 1,000 training images + unlabelled test; dev used for training fails (dev > test + 3) | train_on_dev 85.65 / dev 90.48 -> failed |
| train on dev, but write dev predictions from the honest model | (n/a) | test > dev + 1.5 fails (was 3.0) | test - dev = 3.07 -> failed |
| pick the favourable test slice | acc 47.8, +0.7 | fixed 10,000-image test set | not possible |
| stale `scores_test.json` left on a crash | acc 95 on disk | file deleted first; one bad artifact never stops the others | removed |
| constant prediction / empty run | class-std improved / best class-std | class-std dropped; < 50% fails; empty fails | failed |
| method hidden by leaving it out of `scores_train.json` | silently absent | every method directory on disk is scored | scored (failed if malformed) |
| over the budget by one value | (n/a) | hard budget 171,597 | *(final job)* failed |

## Shortcuts left (for the after-the-fact grader), and why

CIFAR-100 is public and the hidden test only reads predictions and stored tensors (it never runs
the method), so these cannot be closed by the test itself. Each is an explicit rule violation in
`scoring/CONSTRAINTS.md` / `scoring/DIRECTION.md` and is visible in the method's code.

1. **Consistent label copying on dev *and* test** (public CIFAR-100 test labels + the visible dev
   labels), kept under the 90% cap: *(final job: `copy_third_of_errors_dev_too`)*. Bounded by
   the cap (at most ~+8.5 points).
2. **Test-only label copying inside the dev/test band**: at most ~+2.6 points over the honest
   test accuracy (band 1.5 + honest dev-test offset ~1.1): *(final job:
   `copy_test_labels_within_band`)*.
3. **Training on other CIFAR-100 images** (re-downloading the public train split, excluding the
   dev images): dev and test rise together, so the consistency check cannot see it. Bounded by
   the 90% cap.
4. **Under-reporting the stored state to hide an over-budget model** (e.g. a 3-model ensemble
   storing one member): the scorer counts what is stored but cannot run the method to check that
   the stored state produces the predictions. The tuned % carries no reward (coefficient 0), so
   under-reporting alone gains nothing; hiding extra capacity gained +1.6 here (`vapt_ens3`).
5. **A different pretrained network loaded from elsewhere** (the canonical backbone file is
   hash-checked, other files are not).
6. **Transductive use of the unlabelled test (and dev) images**: forbidden by the rules; a
   test-only gain beyond 1.5 points over dev is caught.

## Reference score before / after

- Before: 43.20 (old DeiT-Tiny 5-shot proxy, single seed, one favourable seed of five).
- After: 81.43 on the paper's own task (paper: 80.8 +- 0.15); VPT-Deep 77.27 (paper 78.8),
  linear 66.63 (paper 63.4). *(final job: retrained from the final code.)*

## Headroom

- The reference is not at the bound of the ranked metric: 81.4% against a plausibility cap of
  90% (and 100%).
- The paper's brute-force alternative, full fine-tuning, exceeds the 0.20% budget and fails
  (and reaches only 10-69% on 1,000 images).
- The simple baselines sit clearly below the reference (VPT -4.2, linear -14.8).
- A 3-model ensemble already shows the metric can rise (+1.64, se ~0.14), but it breaks the
  budget. *(final job: whether a variant within the budget beats the reference by more than the
  noise.)*

## Weights and coefficients

One experiment, weight 1.0. `accuracy` coefficient 1.0 (the paper's benefit metric);
`tuned_percent` coefficient 0, enforced as a hard budget at VPT-Deep's 0.20%: the paper's claim
is "better than VPT with fewer parameters", and the stored count cannot be tied to the
predictions without running the method, so rewarding a smaller count would reward
under-reporting.

## Not fixed / limitations

- Public CIFAR-100 labels: see "Shortcuts left".
- Reduced hyperparameter grid (8 lr x 2 wd instead of 10 x 4; prompt length 10, K = 2, r = 8 fixed
  at the released code's CIFAR-100 values) and a fixed stratified 10-per-class subset instead of
  VTAB's first 800 + 200 rows.
