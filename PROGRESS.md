# Progress

## What Works

- Paper analysis identified VAPT as deep visual prompt tuning where prompts after the first ViT block are regenerated from current image tokens by per-block LayerNorm, a shared-kernel channel-wise convolution, token-wise projectors, and a shared residual MLP feature projector.
- A compact PyTorch/timm implementation of VPT and VAPT has been added for a scaled CIFAR-100 low-data benchmark. The ViT backbone is frozen and only prompts plus the classifier head are trainable.
- Download commands for CIFAR-100 and a DeiT-Tiny ImageNet-1K checkpoint were verified and encoded in `scripts/download.sh`.

## Results

- No compute-node result yet. The next submitted job smoke-tests VPT and VAPT end-to-end and writes `scoring/scores.json`.

## Remaining

- Run the smoke-test job to verify the method executes end-to-end.
- If the smoke test succeeds, run a longer low-data experiment and compare VAPT against VPT on accuracy plus trainable-parameter constraints.

## Issues

- Local login-node Python does not have PyTorch installed, so only syntax-level validation was possible locally. Model execution is deferred to the compute container where dependencies are installed through `environment/setup.sh`.

## Deviations from Paper

- Paper setting: ViT-B/16 supervised ImageNet-21K on FGVC and VTAB-1K, trained for 100 epochs with grid-searched hyperparameters.
- Current scaled setting: DeiT-Tiny ViT checkpoint on CIFAR-100, with low-data stratified subsets for quick iteration. This preserves the algorithmic procedure: frozen ViT, VPT static deep prompts, and VAPT adaptive prompt experts generated inside ViT blocks. The scale change is to fit the first smoke test within a short job.
- Parameter-efficiency deviation: at tiny embedding dimension, same prompt length does not preserve the paper's VAPT parameter advantage. The benchmark therefore uses fewer VAPT prompt tokens than VPT and reports trainable counts explicitly as a constraint metric.
