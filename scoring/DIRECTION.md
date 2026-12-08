# Research Direction

## Research Problem

Parameter-efficient adaptation of a frozen vision transformer for image classification in the
low-data regime: with 1,000 labelled images and a task-specific state of at most 0.20% of the
backbone, how can the frozen ViT-B/16 be steered to classify CIFAR-100 as accurately as possible?

## Core Contribution

The paper works in the visual prompt-tuning family: learnable tokens inserted into the frozen
transformer's layers. Its point is that the expressiveness of what the inserted tokens can
contribute matters more than their number, so a richer parameterisation can beat static prompts
while storing fewer values. Future work should improve how task-specific information enters the
frozen network at a fixed parameter budget.

## Approach Scope

In bounds: how inserted tokens or other lightweight task-specific modules are parameterised,
conditioned, placed, initialised, regularised and optimised; the classification head; training
schedules, augmentation and test-time transformations of single images; hyperparameter search
on the 800/200 split or the dev images. The frozen backbone must remain the visual
representation, and every learned value counts against the 171,597-value budget.

## Out of Bounds

- Fine-tuning or replacing the backbone, or adding other pretrained networks.
- Exceeding the parameter budget, including through ensembles whose combined state exceeds it.
- Training on any images beyond the 1,000 training images (the dev images, the rest of
  CIFAR-100, external data), or adapting to the test images.
- Using CIFAR-100 test labels from any source.
