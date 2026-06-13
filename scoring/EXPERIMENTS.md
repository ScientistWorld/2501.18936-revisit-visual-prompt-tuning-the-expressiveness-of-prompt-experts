# Experiment Overview

## cifar100_low_data_prompting

This experiment checks whether the reproduced system improves classification performance in a low-data transfer setting while keeping adaptation parameter count small. It compares methods on the same fixed CIFAR-100 subset, pretrained backbone, preprocessing, and evaluation split. The experiment is meant to capture the paper's central tradeoff: better downstream accuracy without simply training substantially more task-specific parameters.
