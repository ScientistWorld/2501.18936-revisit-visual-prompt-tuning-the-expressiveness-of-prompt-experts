# Problem Definition

## Research Question

The task is parameter-efficient adaptation of a pretrained vision transformer to downstream image classification tasks. A solution should improve target-task accuracy while keeping the pretrained backbone frozen and training only a small number of additional parameters plus the classification head.

## Why It Matters

Full fine-tuning of large vision backbones is expensive and stores a separate full model per task. Parameter-efficient adaptation makes it practical to reuse a single pretrained model across many domains with much smaller task-specific state.

## Success Criteria

A successful method should achieve higher classification accuracy than a static prompt-tuning baseline under the same frozen-backbone setting, while maintaining a low fraction of trainable parameters. The evaluation must report both task accuracy and trainable-parameter overhead.
