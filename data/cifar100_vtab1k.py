"""Loaders for the CIFAR-100 VTAB-1k-style data prepared by scripts/download.sh.

Splits (all images are uint8 arrays shaped N x 3 x 32 x 32):
  train800 / val200  -- 8 + 2 labelled images per class; together the 1,000-image training set
  train1k            -- train800 followed by val200 (what a final model is trained on)
  train200           -- 2 labelled images per class (subset of train800)
  dev                -- 5,000 labelled images (50 per class) for visible evaluation only
  test               -- the 10,000 CIFAR-100 test images, without labels

`preprocess` implements the VTAB-1k input pipeline used by the paper: a bilinear resize
of the 32x32 image to 224x224, scaling to [0, 1] and ImageNet mean/std normalisation,
with no augmentation. It runs on whatever device the batch is on (GPU is fastest).
"""
import json
import os
from typing import Optional, Tuple

import numpy as np

DATA_DIR = os.environ.get("CIFAR100_VTAB1K_DIR", "/home/user/data/downloads/cifar100_vtab1k")
NUM_CLASSES = 100
NUM_DEV = 5000
NUM_TEST = 10000
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_LABELLED = ("train800", "val200", "train200", "dev")


def _read_images(name: str, data_dir: str) -> np.ndarray:
    raw = np.fromfile(os.path.join(data_dir, f"{name}.u8"), dtype=np.uint8)
    if raw.size % 3072:
        raise ValueError(f"{name}.u8 is not a whole number of 3x32x32 images")
    return raw.reshape(-1, 3, 32, 32)


def _read_labels(name: str, data_dir: str) -> np.ndarray:
    with open(os.path.join(data_dir, f"{name}_labels.json")) as handle:
        return np.asarray(json.load(handle), dtype=np.int64)


def load_split(name: str, data_dir: str = DATA_DIR) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (images uint8 [N,3,32,32], labels int64 [N] or None for the unlabelled test split)."""
    if name == "train1k":
        a_x, a_y = load_split("train800", data_dir)
        b_x, b_y = load_split("val200", data_dir)
        return np.concatenate([a_x, b_x]), np.concatenate([a_y, b_y])
    if name == "test":
        images = _read_images("test", data_dir)
        if images.shape[0] != NUM_TEST:
            raise ValueError("test.u8 must hold the 10,000 CIFAR-100 test images")
        return images, None
    if name not in _LABELLED:
        raise ValueError(f"unknown split {name!r}")
    images = _read_images(name, data_dir)
    labels = _read_labels(name, data_dir)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{name}: {images.shape[0]} images but {labels.shape[0]} labels")
    return images, labels


def preprocess(batch_uint8, size: int = 224):
    """uint8 torch tensor [B,3,32,32] -> normalised float tensor [B,3,size,size] (VTAB-1k style)."""
    import torch
    import torch.nn.functional as F

    x = batch_uint8.float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std
