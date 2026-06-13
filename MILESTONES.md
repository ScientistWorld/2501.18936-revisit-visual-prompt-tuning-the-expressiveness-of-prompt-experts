# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 05:38] - method_runs
- Implemented the paper's actual VAPT computation: frozen ViT, static first-layer prompts, adaptive prompts generated from image tokens by per-block LayerNorm, shared-channel convolution, token-wise projectors, and a shared prompt MLP.
- Smoke-test job ran VPT and VAPT end-to-end and produced evaluator-compatible prediction artifacts.

### [2026-06-13 05:38] - core_claim
- Ran the scaled CIFAR-100 low-data benchmark with the same frozen DeiT-Tiny backbone for VPT and VAPT.
- Reproduced the central claim in the few-shot setting: VAPT reached 43.53% accuracy versus 40.56% for VPT, while using fewer trainable parameters (46,208 versus 65,380).
- Packaged reusable scripts, evaluation, scoring targets, constraints, and reproducibility documentation.
