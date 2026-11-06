# Revisit Visual Prompt Tuning: The Expressiveness of Prompt Experts

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.18936"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.18936-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.18936](https://arxiv.org/abs/2501.18936) |
|:---|:---|
| **Domain** | Computer Vision / Parameter-Efficient Transfer Learning |
| **TL;DR** | The paper makes visual prompt tuning input-adaptive so a frozen ViT receives image-specific prompt experts instead of one static prompt set per task. |

## Summary

The paper studies how to adapt pretrained vision transformers to downstream image classification with a small number of trainable parameters. Standard visual prompt tuning learns fixed prompts that are shared by all inputs, which limits expressiveness. VAPT generates prompt experts from intermediate image features using lightweight convolutional and projection layers while keeping the backbone frozen. The paper reports higher VTAB and fine-grained classification accuracy than static prompt tuning with fewer trainable parameters.

## Problem

The task is parameter-efficient adaptation of a pretrained image-classification backbone to downstream classification tasks. A solution should improve target-task accuracy while keeping the pretrained backbone frozen and training only a small number of task-specific parameters plus the classification head.

## The paper's method

The paper proposes Visual Adaptive Prompt Tuning (VAPT), a parameter-efficient adaptation method for vision transformers. Instead of using the same learned prompt tokens for every image, VAPT generates prompt experts conditioned on each input image's intermediate patch-token features.

## Key results of the paper

- On VTAB with ViT-B/16, the paper reports mean accuracy improving from 69.43 for VPT-Deep to 72.91 for VAPT.
- The reported trainable-parameter percentage drops from 0.73% for VPT-Deep to 0.36% for VAPT.
- In the Stanford Dogs low-data setting, the paper reports a large gain at 1% data and consistent improvements at larger fractions.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +108.6 |
| `gpt-5.6-sol-xhigh` | +104.6 |
| `gpt-5.6-luna-xhigh` | +93.4 |
| `gpt-5.6-terra-xhigh` | +91.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.18936 --mode innovate --agent claude-code
sw evaluate 2501.18936
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

