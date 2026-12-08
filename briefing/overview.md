# Overview

- **Paper ID:** 2501.18936
- **Title:** Revisit Visual Prompt Tuning: The Expressiveness of Prompt Experts
- **Domain:** Computer Vision / Parameter-Efficient Transfer Learning
- **TL;DR:** The paper makes visual prompt tuning input-adaptive so a frozen ViT receives image-specific prompt experts instead of one static prompt set per task.

## Short Summary

The paper studies how to adapt pretrained vision transformers to downstream image classification with a small number of trainable parameters. Standard visual prompt tuning learns fixed prompts that are shared by all inputs, which limits expressiveness. VAPT generates prompt experts from intermediate image features using lightweight convolutional and projection layers while keeping the backbone frozen. The paper reports higher VTAB and fine-grained classification accuracy than static prompt tuning with fewer trainable parameters.

## Key Results

- On VTAB with ViT-B/16, the paper reports mean accuracy improving from 69.43 for VPT-Deep to 72.91 for VAPT.
- The reported trainable-parameter percentage drops from 0.73% for VPT-Deep to 0.36% for VAPT.
- In the Stanford Dogs low-data setting, the paper reports a large gain at 1% data and consistent improvements at larger fractions.

## This Gym

One experiment at the paper's own scale: VTAB-1k CIFAR-100 (1,000 labelled training images)
with the paper's frozen ViT-B/16 supervised on ImageNet-21k, scored on the 10,000 CIFAR-100
test images (mean of 3 runs). The paper reports 63.4 (linear), 78.8 (VPT-Deep, 0.20% tuned) and
80.8 (VAPT, 0.15% tuned) on this task; the gym's reproduction gives 66.6 / 77.1 / 81.0 with
0.090 / 0.197 / 0.154% tuned. Accuracy is ranked; the task-specific state must stay within
VPT-Deep's 0.20% of the backbone.
