# Evaluation

## Metrics

- **Accuracy**: fraction of correct top-1 predictions on the held-out test split; higher is better.
- **Tuned percent**: percentage of total model parameters that are trainable for the target task; lower is better when accuracy is comparable.
- **Trainable parameters**: absolute number of trainable parameters; lower is better when accuracy is comparable.

## Baselines and Targets

The main baseline is static visual prompt tuning with a frozen pretrained vision transformer and a trainable classification head. The target is to exceed this baseline's accuracy while using fewer trainable prompt parameters. The paper reports that its proposed method improves average accuracy over static prompt tuning on VTAB while reducing tuned parameter percentage from roughly 0.73% to 0.36% for ViT-B/16.

This reproduction uses a scaled benchmark on CIFAR-100 with a smaller DeiT-Tiny backbone because it can be trained within the available budget. The paper's reported VTAB numbers are kept in `scoring/reference.json` as reference targets, while `scoring/scores.json` contains only numbers produced by the reproduction run.

## Evaluation Protocol

Run the baseline and candidate method on the same CIFAR-100 stratified train/test subsets, using the same pretrained backbone, image preprocessing, optimizer family, number of epochs, and batch size. The method scripts write prediction artifacts under `checkpoints/cifar100_prompting/`, and `scripts/evaluate.sh` scores those artifacts without importing method code.
