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
