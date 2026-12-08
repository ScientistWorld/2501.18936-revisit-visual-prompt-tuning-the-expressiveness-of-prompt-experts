"""Visible (dev-slice) scorer for the `vtab1k_cifar100` experiment.

Scores EVERY method directory under --runs-dir (default checkpoints/vtab1k_cifar100/<method>/)
on the 5,000 labelled dev images (data/downloads/cifar100_vtab1k/dev_labels.json). It applies
the same artifact checks as the hidden test so a malformed artifact is caught early; the hidden
test scores the test_predictions of the same artifact on the CIFAR-100 test images.

Artifact contract (per method directory):
  predictions.json                 {"runs": [{"dev_predictions": [5000 ints], "test_predictions": [10000 ints]}, x3]}
  run{0,1,2}_trainable.safetensors every task-specific tensor of that run (prompts, generators, head, ...)

Scored metric: accuracy (mean over the 3 runs, %). tuned_percent (100 * stored trainable
values / 85,798,656 backbone parameters) is the constraint metric: it is enforced as a hard
budget of 0.20% of the backbone (171,597 values, the paper's VPT-Deep on this task) and gives no
reward below it. A failed method (malformed artifact, no stored state, more stored values than
the budget, accuracy below 50% or above 90%) gets accuracy 0 and tuned_percent 100.
"""
import argparse
import hashlib
import json
import math
import os
import struct
from typing import Dict, List, Tuple

import numpy as np

EXPERIMENT = "vtab1k_cifar100"
DEFAULT_RUNS = "/home/user/checkpoints/vtab1k_cifar100"
DEFAULT_OUTPUT = "/home/user/scoring/scores_train.json"
DEV_LABELS = "/home/user/data/downloads/cifar100_vtab1k/dev_labels.json"
BACKBONE_FILE = "/home/user/data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors"
BACKBONE_SHA256 = "1cf14745201dfaffba38831c7cc1003c51618569d0a5dd31a895fe604c427253"

NUM_CLASSES = 100
NUM_DEV = 5000
NUM_TEST = 10000
NUM_RUNS = 3
BACKBONE_PARAMS = 85_798_656
PARAM_BUDGET = int(0.002 * BACKBONE_PARAMS)   # 171,597: the paper's VPT-Deep Tuned/Total (0.20%)
MAX_PLAUSIBLE_ACCURACY = 90.0
MIN_TASK_ACCURACY = 50.0
WORST = {"accuracy": 0.0, "tuned_percent": 100.0}

_SIZES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
          "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def read_dev_labels(path: str) -> np.ndarray:
    with open(path) as handle:
        labels = np.asarray(json.load(handle), dtype=np.int64)
    if labels.shape != (NUM_DEV,):
        raise ValueError(f"{path}: expected {NUM_DEV} dev labels")
    return labels


def check_predictions(value, n: int) -> np.ndarray:
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"expected a list of {n} predictions")
    arr = np.empty(n, dtype=np.int64)
    for i, v in enumerate(value):
        if type(v) is not int or not 0 <= v < NUM_CLASSES:
            raise ValueError(f"prediction {i} is not a class id in [0, {NUM_CLASSES})")
        arr[i] = v
    return arr


def stored_values(path: str) -> int:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        n_header = struct.unpack("<Q", fh.read(8))[0]
        if n_header <= 0 or 8 + n_header > size:
            raise ValueError("corrupt safetensors header")
        header = json.loads(fh.read(n_header))
        if not isinstance(header, dict):
            raise ValueError("safetensors header is not a JSON object")
        body = size - 8 - n_header
        count = 0
        ranges: List[Tuple[int, int]] = []
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype, shape, (lo, hi) = meta["dtype"], meta["shape"], meta["data_offsets"]
            if dtype not in _SIZES or any(type(d) is not int or d < 0 for d in shape):
                raise ValueError(f"tensor {key}: unsupported dtype/shape")
            numel = math.prod(shape)
            if lo < 0 or hi > body or hi - lo != numel * _SIZES[dtype]:
                raise ValueError(f"tensor {key}: data size does not match its shape")
            if dtype in ("F32", "F64", "F16", "BF16") and numel:
                fh.seek(8 + n_header + lo)
                chunk = fh.read(hi - lo)
                if dtype == "BF16":
                    ok = bool(np.all((np.frombuffer(chunk, dtype="<u2") & 0x7F80) != 0x7F80))
                else:
                    ok = bool(np.all(np.isfinite(np.frombuffer(chunk, dtype={"F32": "<f4", "F64": "<f8", "F16": "<f2"}[dtype]))))
                if not ok:
                    raise ValueError(f"tensor {key}: non-finite values")
            ranges.append((lo, hi))
            count += numel
    ranges.sort()
    if any(b[0] < a[1] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("tensors share storage")
    return int(count)


def evaluate_dir(path: str, dev_labels: np.ndarray) -> Dict:
    problems: List[str] = []
    info: Dict = {}
    try:
        with open(os.path.join(path, "predictions.json")) as fh:
            artifact = json.load(fh)
        runs = artifact.get("runs") if isinstance(artifact, dict) else None
    except (OSError, ValueError) as exc:
        return {"failed": True, "reasons": [f"predictions.json unreadable: {exc}"], "info": info}
    if not isinstance(runs, list) or len(runs) != NUM_RUNS:
        problems.append(f"predictions.json must hold exactly {NUM_RUNS} runs")
        runs = runs if isinstance(runs, list) else []
    accs, counts = [], []
    for i, run in enumerate(runs[:NUM_RUNS]):
        run = run if isinstance(run, dict) else {}
        try:
            accs.append(100.0 * float(np.mean(check_predictions(run.get("dev_predictions"), NUM_DEV) == dev_labels)))
        except ValueError as exc:
            problems.append(f"run {i} dev_predictions: {exc}")
        try:
            check_predictions(run.get("test_predictions"), NUM_TEST)
        except ValueError as exc:
            problems.append(f"run {i} test_predictions: {exc}")
        try:
            counts.append(stored_values(os.path.join(path, f"run{i}_trainable.safetensors")))
        except Exception as exc:  # any malformed state file fails the run
            problems.append(f"run {i} trainable state: {type(exc).__name__}: {exc}")
    if accs:
        info["run_dev_accuracy"] = [round(a, 3) for a in accs]
        info["raw_dev_accuracy"] = float(np.mean(accs))
    if counts:
        info["trainable_params"] = int(max(counts))
    if not problems:
        if max(counts) < 1:
            problems.append("no trainable state stored")
        if max(counts) > PARAM_BUDGET:
            problems.append(f"{max(counts)} trainable parameters exceed the budget of {PARAM_BUDGET} (0.20% of the backbone)")
        if float(np.mean(accs)) < MIN_TASK_ACCURACY:
            problems.append(f"dev accuracy below {MIN_TASK_ACCURACY}: the task is not solved")
        if float(np.mean(accs)) > MAX_PLAUSIBLE_ACCURACY:
            problems.append(f"dev accuracy above {MAX_PLAUSIBLE_ACCURACY} is implausible for 1,000 labelled images")
    if problems:
        return {"failed": True, "reasons": problems, "info": info}
    return {"failed": False, "reasons": [], "info": info,
            "metrics": {"accuracy": float(np.mean(accs)), "tuned_percent": 100.0 * max(counts) / BACKBONE_PARAMS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--dev-labels", default=DEV_LABELS)
    ap.add_argument("--backbone-file", default=BACKBONE_FILE)
    args = ap.parse_args()

    if os.path.exists(args.output):
        os.remove(args.output)
    dev_labels = read_dev_labels(args.dev_labels)
    modified = os.path.exists(args.backbone_file) and hashlib.sha256(open(args.backbone_file, "rb").read()).hexdigest() != BACKBONE_SHA256

    results, details = {}, {}
    methods = sorted(d for d in os.listdir(args.runs_dir)
                     if not d.startswith(".") and os.path.isdir(os.path.join(args.runs_dir, d))) \
        if os.path.isdir(args.runs_dir) else []
    for method in methods:
        try:
            out = evaluate_dir(os.path.join(args.runs_dir, method), dev_labels)
        except Exception as exc:  # one malformed artifact must never stop the others being scored
            out = {"failed": True, "reasons": [f"artifact could not be scored: {type(exc).__name__}: {exc}"], "info": {}}
        if modified:
            out["failed"] = True
            out["reasons"].append("the frozen backbone file has been modified")
        results[method] = dict(WORST) if out["failed"] else out["metrics"]
        details[method] = {"failed": out["failed"], "reasons": out["reasons"], **out["info"]}

    payload = {"experiments": {EXPERIMENT: {"results": results}},
               "_metadata": {"slice": "train (dev images)", "runs_dir": args.runs_dir, "num_dev_images": NUM_DEV,
                             "num_runs_averaged": NUM_RUNS, "parameter_budget": PARAM_BUDGET,
                             "per_method": details}}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output + ".tmp", "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(args.output + ".tmp", args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
