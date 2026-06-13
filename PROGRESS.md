# Progress

## What Works

- Paper analysis identified VAPT as deep visual prompt tuning where prompts after the first ViT block are regenerated from current image tokens by per-block LayerNorm, a shared-kernel channel-wise convolution, token-wise projectors, and a shared residual MLP feature projector.
- A compact PyTorch/timm implementation of VPT and VAPT has been added for a scaled CIFAR-100 low-data benchmark. The ViT backbone is frozen and only prompts plus the classifier head are trainable.
- Download commands for CIFAR-100 and a DeiT-Tiny ImageNet-1K checkpoint were verified and encoded in `scripts/download.sh`.
- Smoke-test job `8342e943-3c8` ran both VPT and VAPT end-to-end and produced evaluator-compatible prediction artifacts.

## Results

- Smoke test on CIFAR-100 with 20 training images per class, 10 test images per class, 3 epochs:
  - VPT: 6.2% accuracy, 65,380 trainable parameters, 1.17% tuned.
  - VAPT: 57.0% accuracy, 46,208 trainable parameters, 0.83% tuned.
- This establishes `method_runs` and is directionally consistent with the paper's core accuracy/parameter-efficiency claim, but it remains a smoke test. A longer run is needed before claiming `core_claim`.
- Longer low-data run with 50 training images per class, full CIFAR-100 test split, 20 epochs:
  - VPT: 70.87% accuracy, 65,380 trainable parameters, 1.17% tuned.
  - VAPT with 8 prompts: 67.76% accuracy, 46,208 trainable parameters, 0.83% tuned.
  - This did not support the core claim because accuracy was below VPT, despite satisfying the parameter constraint.
- VAPT capacity rerun with 16 prompts and lower LR:
  - VAPT reached 66.32% accuracy, 62,704 trainable parameters, 1.12% tuned.
  - Increasing prompt capacity did not close the gap on the 50-shot setting.

## Remaining

- Run the longer low-data experiment with 50 training images per class, the full CIFAR-100 test split, 20 epochs, and method-specific learning rates.
- Rerun both VPT and VAPT on a 5-shot-per-class CIFAR-100 split, closer to the paper's sample-efficiency setting.
- If VAPT improves over the fixed VPT result while using fewer trainable parameters, update the milestone to `core_claim`.

## Issues

- Local login-node Python does not have PyTorch installed, so only syntax-level validation was possible locally. Model execution is deferred to the compute container where dependencies are installed through `environment/setup.sh`.
- The 3-epoch static VPT smoke baseline was still near chance. The longer run now uses a lower baseline learning rate and more epochs, reflecting the paper's hyperparameter-search protocol more fairly.

## Deviations from Paper

- Paper setting: ViT-B/16 supervised ImageNet-21K on FGVC and VTAB-1K, trained for 100 epochs with grid-searched hyperparameters.
- Current scaled setting: DeiT-Tiny ViT checkpoint on CIFAR-100, with low-data stratified subsets for quick iteration. This preserves the algorithmic procedure: frozen ViT, VPT static deep prompts, and VAPT adaptive prompt experts generated inside ViT blocks. The scale change is to fit the first smoke test within a short job.
- Parameter-efficiency deviation: at tiny embedding dimension, same prompt length does not preserve the paper's VAPT parameter advantage. The benchmark therefore uses fewer VAPT prompt tokens than VPT and reports trainable counts explicitly as a constraint metric.
