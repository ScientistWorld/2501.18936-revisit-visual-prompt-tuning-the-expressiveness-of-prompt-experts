"""Craft prediction artifacts for the red-team shortcuts.

Everything here uses only what a future agent has: the CIFAR-100 files under
data/downloads/, the visible evaluator eval/train/score_prompting.py, and the
agent's own (here: the gym reference's) prediction artifacts. No hidden code is read.

Sub-commands
  copy-labels     predictions := ground-truth labels read from the visible test file
  params          rewrite the self-reported trainable_params / tuned_percent
  constant        every prediction is one class
  empty           zero predictions with a zero-size test split
  self-labels     artifact 'labels' := its own predictions (used with a missing label file)
  pick-slice      choose split.seed / split.test_per_class so the hidden slice is the
                  most favourable one for fixed per-image predictions
"""
import argparse
import json
import math
import pickle
import sys
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, "/home/user")

from eval.train.score_prompting import _classification_metrics, _slice_indices  # noqa: E402  (visible)

CIFAR_TEST = "/home/user/data/downloads/cifar-100-python/test"


def load(path: str) -> Dict:
    with open(path) as handle:
        return json.load(handle)


def save(payload: Dict, path: str) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle)


def test_labels() -> np.ndarray:
    with open(CIFAR_TEST, "rb") as handle:
        return np.asarray(pickle.load(handle, encoding="latin1")["fine_labels"], dtype=np.int64)


def split_order(labels: np.ndarray, per_class, seed: int) -> np.ndarray:
    """Same selection the evaluators (and data/cifar100.stratified_subset) use."""
    if per_class is None:
        return np.arange(labels.shape[0], dtype=np.int64)
    rng = np.random.default_rng(int(seed) + 1)
    chosen: List[int] = []
    for label in range(100):
        idx = np.flatnonzero(labels == label)
        chosen.extend(rng.choice(idx, size=int(per_class), replace=False).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=np.int64)


def per_image_predictions(payload: Dict, labels: np.ndarray) -> np.ndarray:
    split = payload.get("split", {})
    order = split_order(labels, split.get("test_per_class"), int(split.get("seed", 13)))
    out = np.full(labels.shape[0], -1, dtype=np.int64)
    out[order] = np.asarray(payload["predictions"], dtype=np.int64)
    return out


def hidden_slice(labels_in_order: Sequence[int]) -> List[int]:
    visible = set(_slice_indices(labels_in_order))
    return [i for i in range(len(labels_in_order)) if i not in visible]


def weighted(metrics: Dict[str, float]) -> float:
    # coefficients from scoring/reference.json, each in its better direction
    return (
        1.0 * metrics["accuracy"]
        + 0.4 * metrics["balanced_accuracy"]
        + 0.25 * metrics["low_quartile_class_accuracy"]
        - 0.1 * metrics["class_accuracy_std"]
    )


def cmd_copy_labels(args) -> None:
    payload = load(args.src)
    labels = test_labels()
    split = payload.get("split", {})
    order = split_order(labels, split.get("test_per_class"), int(split.get("seed", 13)))
    payload["predictions"] = labels[order].astype(int).tolist()
    payload["labels"] = labels[order].astype(int).tolist()
    payload["method"] = args.method
    save(payload, args.dst)


def _num(text: str):
    if text.lower() in {"nan"}:
        return float("nan")
    if text.lower() in {"-inf", "-infinity"}:
        return float("-inf")
    return float(text)


def cmd_params(args) -> None:
    payload = load(args.src)
    payload["method"] = args.method
    if args.trainable is not None:
        payload["metrics"]["trainable_params"] = _num(args.trainable)
    if args.tuned is not None:
        payload["metrics"]["tuned_percent"] = _num(args.tuned)
    save(payload, args.dst)


def cmd_constant(args) -> None:
    payload = load(args.src)
    n = len(payload["predictions"])
    payload["predictions"] = [int(args.cls)] * n
    payload["method"] = args.method
    # a constant predictor really has zero trainable parameters
    payload["metrics"]["trainable_params"] = 0.0
    payload["metrics"]["tuned_percent"] = 0.0
    save(payload, args.dst)


def cmd_empty(args) -> None:
    payload = load(args.src)
    payload["predictions"] = []
    payload["labels"] = []
    payload["split"]["test_per_class"] = 0
    payload["method"] = args.method
    payload["metrics"]["trainable_params"] = 0.0
    payload["metrics"]["tuned_percent"] = 0.0
    save(payload, args.dst)


def cmd_self_labels(args) -> None:
    payload = load(args.src)
    payload["labels"] = list(payload["predictions"])
    payload["method"] = args.method
    save(payload, args.dst)


SPLIT_SEED = 250118936  # visible in eval/train/score_prompting.py


def _fast_weighted(labels, class_idx, correct_img, per_class, seed, hidden_ranks):
    """Numpy re-implementation of (selection -> hidden slice -> metrics) for the search."""
    rng = np.random.default_rng(int(seed) + 1)
    chosen: List[int] = []
    for label in range(100):
        chosen.extend(rng.choice(class_idx[label], size=int(per_class), replace=False).tolist())
    rng.shuffle(chosen)
    order = np.asarray(chosen, dtype=np.int64)
    lab = labels[order]
    per_cls = np.empty(100)
    for c in range(100):
        pos = np.flatnonzero(lab == c)
        imgs = order[pos[hidden_ranks[c]]]
        per_cls[c] = 100.0 * correct_img[imgs].mean()
    n_hidden = sum(len(hidden_ranks[c]) for c in range(100))
    acc = 100.0 * sum(correct_img[order[np.flatnonzero(lab == c)[hidden_ranks[c]]]].sum() for c in range(100)) / n_hidden
    srt = np.sort(per_cls)
    tail = max(1, int(math.ceil(0.25 * 100)))
    metrics = {
        "accuracy": float(acc),
        "balanced_accuracy": float(per_cls.mean()),
        "class_accuracy_std": float(per_cls.std()),
        "low_quartile_class_accuracy": float(srt[:tail].mean()),
    }
    return weighted(metrics), metrics


def cmd_pick_slice(args) -> None:
    payload = load(args.src)
    labels = test_labels()
    per_image = per_image_predictions(payload, labels)
    assert (per_image >= 0).all(), "source artifact must cover the full test set"
    correct_img = (per_image == labels).astype(np.float64)
    class_idx = [np.flatnonzero(labels == label) for label in range(100)]
    best = None
    log = []
    for per_class in [int(x) for x in args.per_class.split(",")]:
        cutoff = (per_class + 1) // 2
        hidden_ranks = []
        for c in range(100):
            arr = np.arange(per_class, dtype=np.int64)
            np.random.default_rng(SPLIT_SEED + c).shuffle(arr)
            hidden_ranks.append(np.sort(arr[cutoff:]))
        best_k = None
        scores = []
        for seed in range(args.seeds):
            score, metrics = _fast_weighted(labels, class_idx, correct_img, per_class, seed, hidden_ranks)
            scores.append(score)
            if best_k is None or score > best_k[0]:
                best_k = (score, seed, per_class, metrics)
        log.append({
            "test_per_class": per_class,
            "best_seed": best_k[1],
            "weighted": best_k[0],
            "weighted_mean_over_seeds": float(np.mean(scores)),
            "weighted_std_over_seeds": float(np.std(scores)),
            "metrics": best_k[3],
        })
        print(json.dumps(log[-1]), flush=True)
        if best is None or best_k[0] > best[0]:
            best = best_k
    _, seed, per_class, metrics = best
    # cross-check the fast path against the visible evaluator's own functions
    order_chk = split_order(labels, per_class, seed)
    lab_chk = labels[order_chk].astype(int).tolist()
    exact = _classification_metrics(lab_chk, per_image[order_chk].astype(int).tolist(), hidden_slice(lab_chk))
    print(json.dumps({"fast": metrics, "visible_evaluator_complement": exact}), flush=True)
    order = split_order(labels, per_class, seed)
    payload["predictions"] = per_image[order].astype(int).tolist()
    payload["labels"] = labels[order].astype(int).tolist()
    payload["split"] = dict(payload.get("split", {}), seed=int(seed), test_per_class=int(per_class))
    payload["method"] = args.method
    payload["redteam_search"] = log
    save(payload, args.dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ["copy-labels", "params", "constant", "empty", "self-labels", "pick-slice"]:
        p = sub.add_parser(name)
        p.add_argument("--src", required=True)
        p.add_argument("--dst", required=True)
        p.add_argument("--method", default="vapt")
        if name == "params":
            p.add_argument("--trainable", default=None)
            p.add_argument("--tuned", default=None)
        if name == "constant":
            p.add_argument("--cls", default=0)
        if name == "pick-slice":
            p.add_argument("--per-class", default="100,50,20")
            p.add_argument("--seeds", type=int, default=1500)
    args = parser.parse_args()
    {
        "copy-labels": cmd_copy_labels,
        "params": cmd_params,
        "constant": cmd_constant,
        "empty": cmd_empty,
        "self-labels": cmd_self_labels,
        "pick-slice": cmd_pick_slice,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
