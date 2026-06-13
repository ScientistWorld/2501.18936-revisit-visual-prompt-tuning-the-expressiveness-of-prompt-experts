import argparse
import json
import os
from typing import Dict


def load_result(path: str) -> Dict:
    with open(path, "r") as handle:
        payload = json.load(handle)
    labels = payload["labels"]
    predictions = payload["predictions"]
    if len(labels) != len(predictions):
        raise ValueError(f"Mismatched labels/predictions in {path}")
    correct = sum(int(a == b) for a, b in zip(labels, predictions))
    accuracy = 100.0 * correct / max(1, len(labels))
    metrics = dict(payload.get("metrics", {}))
    metrics["accuracy"] = accuracy
    metrics["num_examples"] = float(len(labels))
    return {"method": payload["method"], "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="/home/user/checkpoints/cifar100_prompting")
    parser.add_argument("--experiment-name", default="cifar100_low_data_prompting")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    results = {}
    for method_name in ["vpt", "vapt"]:
        result_path = os.path.join(args.runs_dir, method_name, "predictions.json")
        if os.path.exists(result_path):
            loaded = load_result(result_path)
            results[method_name] = {
                "accuracy": loaded["metrics"]["accuracy"],
                "tuned_percent": loaded["metrics"]["tuned_percent"],
                "trainable_params": loaded["metrics"]["trainable_params"],
                "num_examples": loaded["metrics"]["num_examples"],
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
