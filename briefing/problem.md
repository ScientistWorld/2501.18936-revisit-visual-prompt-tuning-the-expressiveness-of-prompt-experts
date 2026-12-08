# Problem Definition

## Research Question

How well can a frozen, pretrained vision transformer be adapted to a new image-classification
task when only a very small number of task-specific parameters may be trained and only a small
number of labelled images is available?

The concrete task is the VTAB-1k version of CIFAR-100: 100 classes, **1,000 labelled training
images** (10 per class), a frozen **ViT-B/16 pretrained on ImageNet-21k** (supervised, 85.8M
parameters), and the 10,000 CIFAR-100 test images as the held-out test set. Everything that is
trained for the task (any added modules, tokens, adapters, and the classification head) counts
as task-specific state and must stay within a budget of **0.20% of the backbone
(171,597 stored values)**, which is what the standard deep visual-prompt baseline uses on this task.

## Why It Matters

Fully fine-tuning a large backbone for every downstream task is expensive to train and to store:
each task needs its own copy of an 86M-parameter model. Parameter-efficient adaptation keeps one
shared frozen backbone and stores only a tiny task-specific state per task. The open question is
how to make that tiny state as expressive as possible, especially in the low-data regime that
VTAB-1k represents.

## Success Criteria

A better method reaches higher top-1 accuracy on the CIFAR-100 test images than the provided
reference, under the same conditions: the same frozen backbone, the same 1,000 training images,
three independent training runs, and no more task-specific stored values than the budget.
Accuracy gained by exceeding the parameter budget, by training on any other labelled images, or
by using the test images does not count (such runs are scored as failed).
