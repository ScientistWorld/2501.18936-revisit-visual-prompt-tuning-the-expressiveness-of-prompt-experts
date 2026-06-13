import argparse
import json
import math
import os
from typing import Dict, Iterable, Sequence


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
    return parent or "method"


def _classification_metrics(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    correct = [int(a == b) for a, b in zip(labels, predictions)]
    accuracy = 100.0 * sum(correct) / max(1, len(correct))

    per_class_accuracy = []
    for label in sorted(set(labels)):
        class_hits = [hit for hit, truth in zip(correct, labels) if truth == label]
        if class_hits:
            per_class_accuracy.append(100.0 * sum(class_hits) / len(class_hits))

    balanced_accuracy = sum(per_class_accuracy) / len(per_class_accuracy) if per_class_accuracy else 0.0
    if per_class_accuracy:
        variance = sum((value - balanced_accuracy) ** 2 for value in per_class_accuracy) / len(per_class_accuracy)
        class_accuracy_std = math.sqrt(variance)
    else:
        class_accuracy_std = 0.0
    if per_class_accuracy:
        sorted_class_accuracy = sorted(per_class_accuracy)
        tail_count = max(1, math.ceil(0.25 * len(sorted_class_accuracy)))
        low_quartile_class_accuracy = sum(sorted_class_accuracy[:tail_count]) / tail_count
    else:
        low_quartile_class_accuracy = 0.0

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": balanced_accuracy,
        "low_quartile_class_accuracy": low_quartile_class_accuracy,
        "class_accuracy_std": class_accuracy_std,
        "num_examples": float(len(labels)),
    }


def load_result(path: str) -> Dict:
    with open(path, "r") as handle:
        payload = json.load(handle)
    labels = [int(label) for label in payload["labels"]]
    predictions = [int(prediction) for prediction in payload["predictions"]]
    if len(labels) != len(predictions):
        raise ValueError(f"Mismatched labels/predictions in {path}")
    metrics = dict(payload.get("metrics", {}))
    metrics.update(_classification_metrics(labels, predictions))
    return {"method": _method_key(path, payload), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="/home/user/checkpoints/cifar100_prompting")
    parser.add_argument("--experiment-name", default="cifar100_low_data_prompting")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    results = {}
    for result_path in _prediction_paths(args.runs_dir):
        loaded = load_result(result_path)
        metrics = loaded["metrics"]
        results[loaded["method"]] = {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "low_quartile_class_accuracy": metrics["low_quartile_class_accuracy"],
            "class_accuracy_std": metrics["class_accuracy_std"],
            "tuned_percent": float(metrics["tuned_percent"]),
            "trainable_params": float(metrics["trainable_params"]),
            "num_examples": metrics["num_examples"],
        }
    if not results:
        raise FileNotFoundError(f"No prediction artifacts found under {args.runs_dir}")

    if args.merge and os.path.exists(args.output):
        with open(args.output, "r") as handle:
            payload = json.load(handle)
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[args.experiment_name] = {"results": results}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
