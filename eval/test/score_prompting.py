import argparse
import json
import os
import pickle
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


SLICE = "test"
SPLIT_SEED = 250118936


def _load_json(path: str) -> Dict:
    with open(path, "r") as handle:
        return json.load(handle)


def _prediction_paths(runs_dir: str) -> Iterable[str]:
    root_prediction = os.path.join(runs_dir, "predictions.json")
    if os.path.exists(root_prediction):
        yield root_prediction
    if not os.path.isdir(runs_dir):
        return
    for entry in sorted(os.listdir(runs_dir)):
        path = os.path.join(runs_dir, entry, "predictions.json")
        if os.path.exists(path):
            yield path


def _method_key(path: str, payload: Dict) -> str:
    if payload.get("method"):
        return str(payload["method"])
    parent = os.path.basename(os.path.dirname(path))
    if parent and parent != os.path.basename(os.path.abspath(path)):
        return parent
    return "method"


def _cifar100_eval_labels(data_root: str, split: Dict, expected_count: int) -> Optional[List[int]]:
    test_file = os.path.join(data_root, "test")
    if not os.path.exists(test_file):
        return None
    with open(test_file, "rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    labels = np.asarray(payload["fine_labels"], dtype=np.int64)
    per_class = split.get("test_per_class")
    seed = int(split.get("seed", 13)) + 1
    if per_class is None:
        selected = np.arange(labels.shape[0], dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        selected_indices: List[int] = []
        for label in range(100):
            class_indices = np.flatnonzero(labels == label)
            selected_indices.extend(
                rng.choice(class_indices, size=int(per_class), replace=False).tolist()
            )
        rng.shuffle(selected_indices)
        selected = np.asarray(selected_indices, dtype=np.int64)
    expected_labels = labels[selected].astype(int).tolist()
    if len(expected_labels) != expected_count:
        raise ValueError(
            f"Dataset-derived label count {len(expected_labels)} does not match "
            f"artifact prediction count {expected_count}"
        )
    return expected_labels


def _labels_for_payload(payload: Dict, data_root: str) -> List[int]:
    predictions = payload["predictions"]
    artifact_labels = [int(label) for label in payload.get("labels", [])]
    dataset_labels = _cifar100_eval_labels(
        data_root=data_root,
        split=payload.get("split", {}),
        expected_count=len(predictions),
    )
    if dataset_labels is None:
        if not artifact_labels:
            raise ValueError("No dataset labels available and artifact has no labels")
        if len(artifact_labels) != len(predictions):
            raise ValueError("Artifact labels and predictions have different lengths")
        return artifact_labels
    if artifact_labels and artifact_labels != dataset_labels:
        raise ValueError("Artifact labels do not match CIFAR-100 evaluation labels")
    return dataset_labels


def _slice_indices(labels: Sequence[int]) -> List[int]:
    by_class: Dict[int, List[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[int(label)].append(index)
    selected: List[int] = []
    for label, indices in sorted(by_class.items()):
        rng = np.random.default_rng(SPLIT_SEED + int(label))
        shuffled = np.asarray(indices, dtype=np.int64)
        rng.shuffle(shuffled)
        cutoff = (len(shuffled) + 1) // 2
        selected.extend(int(index) for index in shuffled[cutoff:])
    return sorted(selected)


def _classification_metrics(labels: Sequence[int], predictions: Sequence[int], indices: Sequence[int]) -> Dict[str, float]:
    sliced_labels = [int(labels[i]) for i in indices]
    sliced_predictions = [int(predictions[i]) for i in indices]
    correct = [int(a == b) for a, b in zip(sliced_labels, sliced_predictions)]
    accuracy = 100.0 * sum(correct) / max(1, len(correct))

    per_class_accuracy = []
    for label in sorted(set(sliced_labels)):
        class_hits = [hit for hit, truth in zip(correct, sliced_labels) if truth == label]
        if class_hits:
            per_class_accuracy.append(100.0 * sum(class_hits) / len(class_hits))
    balanced_accuracy = float(np.mean(per_class_accuracy)) if per_class_accuracy else 0.0
    class_accuracy_std = float(np.std(per_class_accuracy)) if per_class_accuracy else 0.0
    if per_class_accuracy:
        sorted_class_accuracy = np.sort(np.asarray(per_class_accuracy, dtype=np.float64))
        tail_count = max(1, int(np.ceil(0.25 * sorted_class_accuracy.shape[0])))
        low_quartile_class_accuracy = float(np.mean(sorted_class_accuracy[:tail_count]))
    else:
        low_quartile_class_accuracy = 0.0
    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": balanced_accuracy,
        "class_accuracy_std": class_accuracy_std,
        "low_quartile_class_accuracy": low_quartile_class_accuracy,
        "num_examples": float(len(indices)),
    }


def _train_methods(path: str, experiment_name: str) -> Optional[List[str]]:
    if not os.path.exists(path):
        return None
    payload = _load_json(path)
    experiment = payload.get("experiments", {}).get(experiment_name, {})
    results = experiment.get("results", {})
    if not isinstance(results, dict):
        raise ValueError(f"Malformed train scores in {path}")
    return sorted(results.keys())


def load_result(path: str, data_root: str) -> Dict:
    payload = _load_json(path)
    predictions = [int(prediction) for prediction in payload["predictions"]]
    labels = _labels_for_payload(payload, data_root=data_root)
    if len(labels) != len(predictions):
        raise ValueError(f"Mismatched labels/predictions in {path}")
    indices = _slice_indices(labels)
    metrics = dict(payload.get("metrics", {}))
    metrics.update(_classification_metrics(labels, predictions, indices))
    return {
        "method": _method_key(path, payload),
        "metrics": metrics,
        "slice": SLICE,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="/home/user/checkpoints/cifar100_prompting")
    parser.add_argument("--experiment-name", default="cifar100_low_data_prompting")
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
    parser.add_argument("--train-scores", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/home/user/data/downloads/cifar-100-python"))
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    required_methods = _train_methods(args.train_scores, args.experiment_name)
    results = {}
    for result_path in _prediction_paths(args.runs_dir):
        loaded = load_result(result_path, data_root=args.data_root)
        if required_methods is not None and loaded["method"] not in required_methods:
            continue
        metrics = loaded["metrics"]
        results[loaded["method"]] = {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "class_accuracy_std": metrics["class_accuracy_std"],
            "low_quartile_class_accuracy": metrics["low_quartile_class_accuracy"],
            "tuned_percent": float(metrics["tuned_percent"]),
            "trainable_params": float(metrics["trainable_params"]),
            "num_examples": metrics["num_examples"],
        }
    if required_methods is not None:
        missing = sorted(set(required_methods) - set(results))
        if missing:
            raise FileNotFoundError(
                "Missing prediction artifacts for train-scored methods: "
                + ", ".join(missing)
            )
    if not results:
        raise FileNotFoundError(f"No prediction artifacts found under {args.runs_dir}")

    if args.merge and os.path.exists(args.output):
        payload = _load_json(args.output)
    else:
        payload = {"experiments": {}}
    payload.setdefault("_metadata", {})["slice"] = SLICE
    payload["_metadata"]["source_runs_dir"] = args.runs_dir
    if required_methods is not None:
        payload["_metadata"]["matched_train_scores"] = args.train_scores
    payload.setdefault("experiments", {})[args.experiment_name] = {"results": results}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
