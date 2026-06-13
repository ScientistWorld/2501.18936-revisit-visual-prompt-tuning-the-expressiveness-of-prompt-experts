# Research Direction

## Research Problem

This benchmark is about parameter-efficient adaptation of frozen vision transformers for image classification. The central question is how to use a very small amount of task-specific trainable state to adapt a pretrained visual backbone to a new dataset.

## Core Contribution

The paper's contribution is in the prompt-tuning family for vision transformers: improving the expressiveness of prompts while preserving the frozen-backbone, low-parameter setting. Future work should improve how task-specific prompt information is formed, conditioned, inserted, regularized, or optimized.

## Approach Scope

In-bounds work should remain within vision-transformer prompt or lightweight-adapter adaptation. A scientist may change prompt parameterization, conditioning signals, projection layers, regularization, initialization, schedules, or prompt placement, provided the frozen backbone remains the main visual representation model and the trainable task-specific state stays small.

## Out of Bounds

- Full fine-tuning of the pretrained backbone.
- Replacing the backbone with a larger or different pretrained model to gain accuracy.
- Training a separate classifier on frozen embeddings without using the prompt/adaptation problem setting.
- Ensembling multiple independently trained backbones.
- Adding external labeled image data or using the test split for training.
