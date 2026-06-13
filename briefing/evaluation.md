# Evaluation

## Metrics

- **Accuracy**: fraction of correct top-1 predictions on the held-out test split; higher is better.
- **Balanced accuracy**: unweighted mean of per-class accuracy; higher is better.
- **Low-quartile class accuracy**: mean accuracy over the weakest quarter of classes; higher is better.
- **Class-accuracy standard deviation**: spread of per-class accuracies; lower is better.
- **Tuned percent**: percentage of total model parameters that are trainable for the target task; lower is better when accuracy is comparable.
- **Trainable parameters**: absolute number of trainable parameters; lower is better when accuracy is comparable.

## Baselines and Targets

The main comparison is against the provided parameter-efficient frozen-backbone baseline with the same data, preprocessing, and classifier-head training. The target is to exceed this baseline's accuracy while using fewer task-specific trainable parameters.

This reproduction uses a scaled benchmark on CIFAR-100 with a smaller pretrained backbone because it can be trained within the available budget. The paper's reported large-scale numbers are kept in `scoring/reference.json` as context, while `scoring/scores.json` contains only numbers produced by the reproduction run.

## Evaluation Protocol

Run the baseline and candidate method on the same CIFAR-100 stratified train/test subsets, using the same pretrained backbone, image preprocessing, optimizer family, number of epochs, and batch size. Candidate runs must write prediction artifacts under a method-specific subdirectory of the run directory, and `scripts/evaluate.sh` scores those artifacts without importing method code.
