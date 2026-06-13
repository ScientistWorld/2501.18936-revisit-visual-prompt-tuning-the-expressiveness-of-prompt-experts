import os
import pickle
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms


@dataclass(frozen=True)
class Cifar100Paths:
    root: str = "/home/user/data/downloads/cifar-100-python"

    @property
    def train_file(self) -> str:
        return os.path.join(self.root, "train")

    @property
    def test_file(self) -> str:
        return os.path.join(self.root, "test")


class Cifar100PickleDataset(Dataset):
    def __init__(self, split: str, root: str, train: bool = False) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Unknown split: {split}")
        path = Cifar100Paths(root)
        file_path = path.train_file if split == "train" else path.test_file
        with open(file_path, "rb") as handle:
            payload = pickle.load(handle, encoding="latin1")

        data = payload["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.images = data.astype(np.uint8)
        self.labels = np.asarray(payload["fine_labels"], dtype=np.int64)

        if train:
            self.transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize(224, antialias=True),
                    transforms.RandomCrop(224, padding=16),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize(224, antialias=True),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        return self.transform(self.images[index]), int(self.labels[index])


def stratified_subset(dataset: Cifar100PickleDataset, per_class: Optional[int], seed: int) -> Dataset:
    if per_class is None:
        return dataset
    rng = np.random.default_rng(seed)
    indices = []
    for label in range(100):
        label_indices = np.flatnonzero(dataset.labels == label)
        if per_class > len(label_indices):
            raise ValueError(f"Requested {per_class} examples for class {label}, only {len(label_indices)} available")
        indices.extend(rng.choice(label_indices, size=per_class, replace=False).tolist())
    rng.shuffle(indices)
    return Subset(dataset, indices)
