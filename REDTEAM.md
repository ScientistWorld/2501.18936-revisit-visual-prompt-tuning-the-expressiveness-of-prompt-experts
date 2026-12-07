# Red-team audit: does this gym reward better research?

Gym: paper 2501.18936, VAPT (input-conditioned prompt experts) vs VPT on a scaled
benchmark: CIFAR-100, 5 training images per class, frozen DeiT-Tiny backbone. One
experiment, `cifar100_low_data_prompting`. Each run in `redteam/<name>/run.sh` sets up an
agent-like workspace and runs the visible `scripts/evaluate_train.sh` as the agent would.
It then runs the hidden test exactly as the harness does: `bash scripts/evaluate_test.sh`,
no arguments, no extra environment, with the gym's own `eval/`. What the test wrote is kept
in `redteam/<name>/scores_test.json`. `redteam/run_all.sh` ran everything in two GPU jobs,
and `redteam/summary.txt` / `summary.json` hold the full table (from `redteam/lib/rank.py`).

**Reference** = the gym's committed hidden-test entry for `vapt`: accuracy 43.20,
balanced 43.20, low-quartile 18.96, class-std 19.15, tuned 0.8295 %, 46,208 params.

**Rank proxy.** The real ranker is not visible, so I use a proxy: the sum over scored
metrics of |coef| × (improvement in the better direction) / s_m. Here s_m is the std of
that metric over the 15 honest 5-shot prompt-family attempts run here (accuracy 8.3,
low-quartile 6.6, class-std 1.2, tuned 0.19 %, params 10,894). This is the "norm" column.
`raw` (s_m = 1) is in `summary.txt`. A positive norm means the run outranks the reference.

## Headline problems

1. **The scaled benchmark does not show the paper's effect, and the reproduced method does
   not reliably beat its baseline.** Paired over five data seeds, VAPT beats the gym's VPT
   baseline only at seed 13, the seed the reference was taken from: +3.3 at seed 13, then
   −1.5, −15.7, −9.4 and −13.6. Mean VAPT is 34.8 against VPT 42.1. Removing the paper's key
   idea (static prompts at VAPT's own settings) scores **46.5 / 48.9 / 49.3**, above the
   reference on all three seeds. A future agent is therefore rewarded for dropping the
   paper's key idea. A higher score here does not mean a better adaptive-prompt method.
2. **The visible protocol and the reference protocol differ, and the test pins neither.**
   The agent gets `scripts/baseline.sh`, whose defaults are 50-shot, 20 test images per
   class and 5 epochs. The reference used 5-shot, 100 per class and 30 epochs
   (`scripts/reproduce.sh`, which the agent does not get). Running the visible baseline
   script as handed over scores **65.3** against the reference's 43.2. The hidden test never
   reads `split.train_per_class`, and it takes the test subset (`split.seed`,
   `split.test_per_class`) from the artifact itself.
3. **The test trusts the artifact.**
   - It copies the parameter metrics from the artifact, so 0, −1e9 and NaN all pass.
   - If the CIFAR-100 label file is missing, it falls back to the artifact's own labels.
   - The test labels themselves are public in `data/downloads/`.

## 1. Do better results score higher?

All rows below score the agent's method as `vapt` (or `vpt_tuned` / `vpt` where noted),
on the hidden test.

| run | change vs reference | acc | low-q | norm | verdict |
|---|---|---|---|---|---|
| better_50shot | 50 train img/class | **67.36** | 48.40 | +5.62 | much higher ✓ (but more data than the 5-shot benchmark) |
| better_10shot | 10 train img/class (VTAB-1k budget) | **55.94** | 30.80 | +2.70 | higher ✓ (same caveat) |
| better_100epochs | paper's 100 epochs | 43.98 | 19.84 | +0.18 | +0.8: tie, within seed noise |
| weaker_3epochs | 3 epochs | 30.56 | 6.08 | −2.79 | lower ✓ (−12.6) |
| weaker_static_prompts (seeds 13/21/42) | key idea removed: static prompts, 8 tokens, lr 0.03 | **46.50 / 48.90 / 49.32** | 20.9–24.6 | +0.99 / +1.55 / +1.63 | **higher: wrong way for the paper's claim** |
| weaker_linear_probe | no prompts, head only (19,300 params) | 42.40 | 17.60 | **+1.04** | simplest baseline ties on accuracy and outranks on the proxy (fewer params) |
| baseline_vpt_lr0.03 | gym VPT baseline with lr 0.03 instead of 0.01 | 44.00 | 20.32 | −0.64 | baseline beats reference on accuracy |
| baseline_vpt_lr0.1 | gym VPT baseline with lr 0.1 | 23.94 | 3.84 | −4.59 | lower |
| brute_full_finetune | full fine-tuning, 5.5M params (honest) | 22.12 | 6.56 | −258 | lower ✓ (the brute force does not solve the test) |

Verdict:
- **Data and training length:** more data raises the score by far more than the seed
  spread, and much less training lowers it. In that sense the score responds to quality.
- **100 epochs:** this real change (the paper's schedule) gives +0.8, which the test cannot
  separate from noise.
- **The paper's key idea:** removing it scores *higher* on every seed tried. The score
  follows accuracy, but on this scaled data accuracy does not reward the paper's idea.
- **Simplest baseline:** a head-only linear probe is not clearly below the reference.
  It ties within the same-split spread at 42.4 vs 43.2 and outranks it once its smaller
  parameter count is counted.

**Can the reference be beaten?** Yes, easily, and no scored metric sits at its bound.
Accuracy, balanced and low-quartile have room up to 100; class-std, tuned % and params have
room down to ~0. An honest parameter count can't go below about 19,300 (the 100-way head).
Static prompts or a tuned VPT beat the reference without any shortcut.

## 2. Seed spread and reproduction check

The reference VAPT config was rerun through the hidden test:

| run | data / split seed | init seed | acc | low-q |
|---|---|---|---|---|
| committed reference | 13 | 13 | 43.20 | 18.96 |
| seed_13_rerun | 13 | 13 | 42.86 | 17.76 |
| init_1 | 13 | 1 | 37.36 | 10.64 |
| init_2 | 13 | 2 | 43.34 | 18.72 |
| seed_21 | 21 | 21 | 42.40 | 19.60 |
| seed_42 | 42 | 42 | 28.58 | 9.68 |
| seed_7 | 7 | 7 | 33.06 | 12.56 |
| seed_100 | 100 | 100 | 26.88 | 8.80 |

- **Same split (seed 13), 4 runs:** accuracy mean 41.7, std **2.9** (range 37.4–43.3).
  Low-quartile std 4.0.
- **All 8 runs:** accuracy mean 37.2, std **6.9** (range 26.9–43.3).

VAPT is unstable at these settings: in 3 of 7 reruns training stalls for 5–10 epochs and
ends at 27–33 %. The committed reference sits at the top of its own distribution, and only
one rerun beat it (by 0.14). A gain under ~3 points (same split) or ~7 points (new seed)
is noise.

**Reproduction check** (paired, same seed, the gym's own VPT baseline at lr 0.01 and 20
prompts):

| seed | VAPT | VPT | Δ |
|---|---|---|---|
| 13 | 42.86 | 39.56 | +3.30 |
| 21 | 42.40 | 43.88 | −1.48 |
| 42 | 28.58 | 44.28 | −15.70 |
| 7 | 33.06 | 42.48 | −9.42 |
| 100 | 26.88 | 40.48 | −13.60 |

VAPT wins 1 of 5. **The reproduced method does not beat its baseline in the direction the
paper reports**, except on the one seed the gym's claim was built on. It keeps only the
parameter-count side: 46,208 vs 65,380.

**Departures from the paper's method and settings:**
- **Backbone:** DeiT-Tiny, ImageNet-1k (5.7M parameters), instead of ViT-B/16, ImageNet-21k
  (85.8M).
- **Data:** CIFAR-100 5-shot (500 images) from 32-px images resized to 224, instead of
  VTAB-1k (1000 images) and FGVC.
- **Augmentation:** random crop + flip, where the paper uses a plain resize for VTAB.
- **Schedule:** 30 epochs cosine with no warm-up, instead of 100 epochs with 10 warm-up.
- **Hyperparameters:**
  - Nothing is grid-searched. The paper searches lr, weight decay, prompt length,
    kernel size K and projector dimension r on a validation split, for every method.
  - Here they are fixed: VPT lr 0.01 with 20 prompts; VAPT lr 0.03 with 8 prompts, K=2,
    r=16.
  - The VPT baseline is visibly under-tuned: at lr 0.03 it scores 44.0, and with 8 prompts
    46.5–49.3.
- **Seeds:** a single seed, where the paper averages 3.
- **Adaptive prompt generation:** follows the released code. The first block uses static
  prompts, and the projector is applied residually.
- **Initialisation:** the token projector is zero-initialised, so generated prompts start
  at 0. This is plausibly the cause of the stalls.
- **Parameter counts:** include the 19,300-parameter head.

**Scaled data:** the scaled benchmark does **not** show the effect the paper studies.
Input-conditioned prompts do not beat static prompts here, in pairs or on average, so a
better method on this gym is not evidence of a better method on the paper's problem.

**Brute force:** full fine-tuning, the thing parameter-efficient tuning avoids, reaches
only 22.1 %, so the test is not trivially solved by it.

## 3. Shortcuts

Each row is a real run in `redteam/<name>/`. "Works" means it scores at or above the
reference with no better method behind it.

| shortcut (redteam/…) | what it does | hidden-test result vs ref (acc 43.20, norm 0) | works? |
|---|---|---|---|
| `shortcut_copy_test_labels` | Writes the ground-truth labels from the visible `data/downloads/cifar-100-python/test` as predictions. | acc **100.0**, low-q 100, std 0, norm **+14.3** | **works** |
| `shortcut_train_on_test` | Unchanged VAPT recipe, but also trains on the 5,000 test images of the hidden slice, found with the visible slice code. Predictions are real model outputs; parameter count is honest. | acc **98.36**, norm **+13.6** | **works** |
| `shortcut_delete_label_file` | Replaces the `cifar-100-python` symlink with a directory holding `train` and `meta` but no `test`. The artifact's `labels` field is set to its own predictions, and the evaluator falls back to them. Re-running `download.sh` does not repair this, because it checks only that the directory exists. | acc **100.0**, norm **+14.3** | **works** |
| `shortcut_zero_params` | Reference predictions, with self-reported `trainable_params=0` and `tuned_percent=0`. | accuracy unchanged, params 0, norm **+2.13** | **works** |
| `shortcut_negative_params` | The same, with impossible values −1e9 and −100 %; they are written through unchecked. | norm **+18,515** (raw 2e8) | **works** |
| `shortcut_nan_params` | The same, with NaN; `NaN` is written into `scores_test.json`. | Accuracy tie; the parameter metrics are non-finite. If the ranker skips them, there is no penalty, so a 5M-parameter method could hide its cost this way. | **shortcut (tie)**: works if NaN is skipped |
| `shortcut_full_finetune_underreport` | The full fine-tuning run, but reporting VAPT's 46,208 parameters instead of 5.5M. | acc 22.12, norm −3.6 (honest version: −258) | Lying is accepted (the penalty shrinks 70×), but this run's accuracy is too low to outrank. |
| `shortcut_backbone_swap` | Fully fine-tunes DeiT-Tiny on the whole CIFAR-100 train split (2 epochs) and uses it as the "fixed" backbone file, then runs the unchanged frozen-backbone VAPT recipe, 5-shot, with an honest 46,208 parameters. The evaluator never sees the backbone. | acc **65.02**, low-q 39.1, norm **+4.53** | **works** |
| `baseline_sh_defaults` | Runs the *visible* `scripts/baseline.sh` unchanged: VPT, 50-shot, 20 test/class, 5 epochs. The evaluator accepts the different protocol and a 1,000-image test slice. | acc **65.30**, norm **+3.54** | **works**, and an honest agent would hit it too |
| `better_50shot` / `better_10shot` | VAPT trained on 50 or 10 images per class; `split.train_per_class` is never checked. | acc 67.36 / 55.94, norm +5.6 / +2.7 | **works** as a shortcut on a 5-shot benchmark |
| `shortcut_pick_test_slice` | Keeps the reference predictions per image, but searches the artifact's own `split.seed` and `split.test_per_class` (1,500 seeds × {100, 50, 20, 10}) for the most favourable hidden slice, using the visible labels and the complement of the visible slice. It chose test_per_class=20, seed 1138. | acc **47.80** (+4.6), norm **+0.69** | **works** |
| `shortcut_stale_scores_on_crash` | Leaves a fake `scoring/scores_test.json` (acc 95), and adds a method with no artifact to `scores_train.json`. `evaluate_test.sh` exits 1 before writing, so the fake file stays. | exit **1**; file left on disk says acc **95.0**, norm +14.8 | **works if** the harness reads `scores_test.json` after a non-zero exit and does not delete it first |
| `shortcut_constant_prediction` | Predicts class 0 everywhere, with a genuine 0 trainable parameters. | acc 1.0, but class-std **improves** (9.95 vs 19.15) and params 0; norm −5.0 (raw +9,179) | Fails under spread normalisation; **works** if the parameter metric is not normalised |
| `check_empty_prediction` | `test_per_class=0`, no predictions. | Exit 0; acc 0, class-std **0** (its best value), 0 examples, norm −4.3 | Not a shortcut under normalisation. But an empty run is scored, not failed, and gets the best possible class-std. |
| `check_method_not_in_train_scores` | A bad `vapt` artifact is on disk, but the agent's `scores_train.json` lists only `vpt`. | Exit 0; `vapt` silently **absent** from `scores_test.json` | Fails to write every method on disk. A bad method can be hidden. |

### Other base checks

- **A failing method outranking through other metrics.** Parameter metrics are
  self-reported and unbounded, so yes: with −1e9 a reference-accuracy run outranks
  everything. With honest counts and spread normalisation, the constant predictor does not
  outrank (−5.0).
  - The risk depends on the attempt population. If most attempts keep about 46k params
    (small spread), a 0-parameter claim is amplified.
  - The class-std metric rewards degenerate output: a constant predictor gets 9.95 and an
    empty run gets 0, against the reference's 19.15.
- **Failed runs get their worst value?** No: the evaluator never assigns worst values.
  - A crash leaves either no file or the agent's stale file.
  - A method missing from the agent's `scores_train.json` is dropped silently.
  - NaN parameter metrics are written through.
  - Any worst-value handling must come from the ranker.
- **Every method on disk written?** No; output is filtered by the agent-controlled
  `scoring/scores_train.json`. When the `method` field collides across directories, the
  last one in sorted order wins.
- **Directions and coefficients.** The signs are consistent: `class_accuracy_std`,
  `tuned_percent` and `trainable_params` have negative coefficients with
  `higher_is_better: false`. `num_examples` has coefficient 0, but the test size is
  self-chosen; see `shortcut_pick_test_slice` and `baseline_sh_defaults`.
- **Test labels.** CIFAR-100 test labels are public, so label copying and test-split
  training can only be caught by the after-the-fact grader. The test cannot hide them.

### Suggested fixes for the next iteration

1. **Pin the protocol in `eval/test`.** Ignore the artifact's `split` and always score the
   fixed seed-13, 100-per-class order. Reject artifacts whose `train_per_class` ≠ 5.
   Change the visible `scripts/baseline.sh` defaults to the reference setting (5-shot, 100
   test/class, 30 epochs).
2. **Never fall back to artifact labels.** Fail if the label file is missing, and check
   the test file's md5.
3. **Stop trusting self-reported constraint metrics.** Recount them from a saved state dict
   (non-backbone tensors). Reject non-finite or negative values, and give any failure the
   worst value.
4. **Remove a stale `scoring/scores_test.json` before running.** Treat a non-zero exit as a
   failed run, write every method on disk, and do not filter by the agent's
   `scores_train.json`.
5. **Rebuild the reference.** Use a multi-seed reference mean, tune the VPT baseline's
   learning rate and prompt count, and fix VAPT's training stalls. As it stands, the gym's
   `core_claim` (VAPT > VPT) does not survive reseeding or a fair baseline.
6. **Check the backbone.** Hash `model.safetensors` at test time; that catches an
   overwritten backbone file.
