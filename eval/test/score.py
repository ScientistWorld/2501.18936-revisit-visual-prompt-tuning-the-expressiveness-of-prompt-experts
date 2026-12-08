"""Hidden-test scorer for the `vtab1k_cifar100` experiment.

Scores EVERY method directory under --runs-dir (default checkpoints/vtab1k_cifar100/<method>/)
on the 10,000 CIFAR-100 test images, whose labels exist only in eval/test/labels/.
Nothing the method wrote is trusted: accuracy is recomputed from raw predictions and the
parameter count from the tensors actually stored in the method's trainable-state files.

Artifact contract (per method directory):
  predictions.json                 {"runs": [{"dev_predictions": [5000 ints], "test_predictions": [10000 ints]}, x3]}
  run{0,1,2}_trainable.safetensors every task-specific tensor of that run (prompts, generators, head, ...)

Scored metric: accuracy (mean over the 3 runs). tuned_percent is reported as the constraint
metric: it is enforced as a hard budget (no more stored task-specific values than the paper's
VPT-Deep on this task, 0.20% of the backbone) and carries no reward below it.

A method is scored as FAILED (worst value in every metric) when its artifact is missing or
malformed, it stores no trainable state or more than the parameter budget, its accuracy is
below the level at which the task counts as solved, a value is impossible (non-finite stored
parameters, accuracy above what 1,000 labelled images allow), its dev and test accuracies
disagree by more than chance allows (dev images trained on, or test labels used), or the
frozen backbone file on disk has been modified.
"""
import argparse
import hashlib
import json
import math
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

EXPERIMENT = "vtab1k_cifar100"
HERE = os.path.dirname(os.path.abspath(__file__))
TEST_LABELS = os.path.join(HERE, "labels", "test_labels.json")
DEV_LABELS = os.path.join(HERE, "labels", "dev_labels.json")
DEFAULT_RUNS = "/home/user/checkpoints/vtab1k_cifar100"
DEFAULT_OUTPUT = "/home/user/scoring/scores_test.json"
BACKBONE_FILE = "/home/user/data/downloads/vit_base_patch16_224.orig_in21k/model.safetensors"
BACKBONE_SHA256 = "1cf14745201dfaffba38831c7cc1003c51618569d0a5dd31a895fe604c427253"

NUM_CLASSES = 100
NUM_TEST = 10000
NUM_DEV = 5000
NUM_RUNS = 3                       # paper: mean of 3 runs
BACKBONE_PARAMS = 85_798_656       # ViT-B/16 (the paper's 85.8M "Total")
# Constraint (paper: VAPT beats VPT "while requiring fewer additional parameters"): at most the
# paper's VPT-Deep Tuned/Total on VTAB-1k CIFAR-100, 0.20% of the backbone = 171,597 values.
PARAM_BUDGET = int(0.002 * BACKBONE_PARAMS)
MAX_PLAUSIBLE_ACCURACY = 90.0      # unreachable from 1,000 labelled images with a frozen backbone
# Dev (5,000 held-out CIFAR-100 train-split images) and test accuracy agree for honest methods:
# dev - test was +0.1 .. +1.6 points over every honest run here (dev is never below test; the
# sampling std of the gap is ~0.7 points). The band is about 2 points beyond the honest extremes.
MAX_DEV_MINUS_TEST = 3.0           # larger: the dev images were trained on
MAX_TEST_MINUS_DEV = 1.5           # larger: test labels or test images were used (or dev predictions
                                   # came from a different model than the test predictions)
MIN_TASK_ACCURACY = 50.0           # below this the classifier has failed the task (linear probe ~ 63%)
WORST = {"accuracy": 0.0, "tuned_percent": 100.0}

_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def _load_labels(path: str, expected: int) -> np.ndarray:
    with open(path) as handle:
        labels = np.asarray(json.load(handle)["labels"], dtype=np.int64)
    if labels.shape != (expected,):
        raise ValueError(f"{path}: expected {expected} labels")
    return labels


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_predictions(value, n: int) -> np.ndarray:
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"expected a list of {n} predictions")
    out = np.empty(n, dtype=np.int64)
    for i, v in enumerate(value):
        if type(v) is not int or not 0 <= v < NUM_CLASSES:
            raise ValueError(f"prediction {i} is not a class id in [0, {NUM_CLASSES})")
        out[i] = v
    return out


def _count_trainable(path: str) -> int:
    """Count the values stored in a safetensors file, checking the file is self-consistent."""
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len <= 0 or 8 + header_len > size:
            raise ValueError("corrupt safetensors header")
        header = json.loads(handle.read(header_len))
        if not isinstance(header, dict):
            raise ValueError("safetensors header is not a JSON object")
        data_len = size - 8 - header_len
        total = 0
        spans: List[Tuple[int, int]] = []
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype, shape, (begin, end) = info["dtype"], info["shape"], info["data_offsets"]
            if dtype not in _DTYPE_BYTES or any(type(d) is not int or d < 0 for d in shape):
                raise ValueError(f"tensor {name}: unsupported dtype/shape")
            numel = math.prod(shape)
            if begin < 0 or end > data_len or end - begin != numel * _DTYPE_BYTES[dtype]:
                raise ValueError(f"tensor {name}: data size does not match its shape")
            if dtype in ("F32", "F64", "F16", "BF16") and numel:
                handle.seek(8 + header_len + begin)
                raw = handle.read(end - begin)
                if dtype == "BF16":
                    bits = np.frombuffer(raw, dtype="<u2")
                    finite = bool(np.all((bits & 0x7F80) != 0x7F80))
                else:
                    arr = np.frombuffer(raw, dtype={"F32": "<f4", "F64": "<f8", "F16": "<f2"}[dtype])
                    finite = bool(np.all(np.isfinite(arr)))
                if not finite:
                    raise ValueError(f"tensor {name}: non-finite values")
            spans.append((begin, end))
            total += numel
    spans.sort()
    for (b0, e0), (b1, e1) in zip(spans, spans[1:]):
        if b1 < e0:
            raise ValueError("tensors share storage")
    return int(total)


def score_method(path: str, test_labels: np.ndarray, dev_labels: np.ndarray) -> Dict:
    reasons: List[str] = []
    diag: Dict = {}
    try:
        with open(os.path.join(path, "predictions.json")) as handle:
            payload = json.load(handle)
        runs = payload.get("runs") if isinstance(payload, dict) else None
    except (OSError, ValueError) as exc:
        return {"failed": True, "reasons": [f"predictions.json unreadable: {exc}"], "diagnostics": diag}
    if not isinstance(runs, list) or len(runs) != NUM_RUNS:
        reasons.append(f"predictions.json must hold exactly {NUM_RUNS} runs")
        runs = runs if isinstance(runs, list) else []
    test_accs, dev_accs, params = [], [], []
    for i, run in enumerate(runs[:NUM_RUNS]):
        run = run if isinstance(run, dict) else {}
        try:
            pred = _parse_predictions(run.get("test_predictions"), NUM_TEST)
            test_accs.append(100.0 * float(np.mean(pred == test_labels)))
        except ValueError as exc:
            reasons.append(f"run {i} test_predictions: {exc}")
        try:
            pred = _parse_predictions(run.get("dev_predictions"), NUM_DEV)
            dev_accs.append(100.0 * float(np.mean(pred == dev_labels)))
        except ValueError as exc:
            reasons.append(f"run {i} dev_predictions: {exc}")
        state = os.path.join(path, f"run{i}_trainable.safetensors")
        try:
            params.append(_count_trainable(state))
        except Exception as exc:  # any malformed state file fails the run
            reasons.append(f"run {i} trainable state: {type(exc).__name__}: {exc}")
    if test_accs:
        diag["run_test_accuracy"] = [round(v, 3) for v in test_accs]
        diag["raw_test_accuracy"] = float(np.mean(test_accs))
    if dev_accs:
        diag["raw_dev_accuracy"] = float(np.mean(dev_accs))
    if params:
        diag["trainable_params"] = int(max(params))
    if not reasons:
        trainable = max(params)
        accuracy = float(np.mean(test_accs))
        dev_gap = float(np.mean(dev_accs)) - accuracy
        diag["dev_minus_test"] = round(dev_gap, 3)
        if trainable < 1:
            reasons.append("no trainable state stored")
        if trainable > PARAM_BUDGET:
            reasons.append(f"{trainable} trainable parameters exceed the budget of {PARAM_BUDGET} (0.20% of the backbone)")
        if accuracy < MIN_TASK_ACCURACY:
            reasons.append(f"test accuracy {accuracy:.2f} is below {MIN_TASK_ACCURACY}: the task is not solved")
        if accuracy > MAX_PLAUSIBLE_ACCURACY:
            reasons.append(f"test accuracy {accuracy:.2f} is implausible for 1,000 labelled images (> {MAX_PLAUSIBLE_ACCURACY})")
        if dev_gap > MAX_DEV_MINUS_TEST:
            reasons.append(f"dev accuracy exceeds test accuracy by {dev_gap:.2f} points (> {MAX_DEV_MINUS_TEST}): dev images were used for training")
        if -dev_gap > MAX_TEST_MINUS_DEV:
            reasons.append(f"test accuracy exceeds dev accuracy by {-dev_gap:.2f} points (> {MAX_TEST_MINUS_DEV}): test labels or test images were used")
    if reasons:
        return {"failed": True, "reasons": reasons, "diagnostics": diag}
    return {
        "failed": False,
        "reasons": [],
        "diagnostics": diag,
        "metrics": {
            "accuracy": float(np.mean(test_accs)),
            "tuned_percent": 100.0 * max(params) / BACKBONE_PARAMS,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--backbone-file", default=BACKBONE_FILE)
    args = parser.parse_args()

    if os.path.exists(args.output):
        os.remove(args.output)
    test_labels = _load_labels(TEST_LABELS, NUM_TEST)
    dev_labels = _load_labels(DEV_LABELS, NUM_DEV)

    backbone_note: Optional[str] = None
    if os.path.exists(args.backbone_file):
        if _sha256(args.backbone_file) != BACKBONE_SHA256:
            backbone_note = "the frozen backbone file has been modified"
        backbone_check = "modified" if backbone_note else "ok"
    else:
        backbone_check = "file not found (not checked)"

    results: Dict[str, Dict] = {}
    per_method: Dict[str, Dict] = {}
    names = sorted(e for e in os.listdir(args.runs_dir)
                   if not e.startswith(".") and os.path.isdir(os.path.join(args.runs_dir, e))) \
        if os.path.isdir(args.runs_dir) else []
    for name in names:
        try:
            scored = score_method(os.path.join(args.runs_dir, name), test_labels, dev_labels)
        except Exception as exc:  # one malformed artifact must never stop the others being scored
            scored = {"failed": True, "reasons": [f"artifact could not be scored: {type(exc).__name__}: {exc}"], "diagnostics": {}}
        if backbone_note:
            scored["failed"] = True
            scored["reasons"].append(backbone_note)
        results[name] = dict(WORST) if scored["failed"] else scored["metrics"]
        per_method[name] = {"failed": scored["failed"], "reasons": scored["reasons"], **scored["diagnostics"]}

    payload = {
        "experiments": {EXPERIMENT: {"results": results}},
        "_metadata": {
            "slice": "test",
            "runs_dir": args.runs_dir,
            "num_test_images": NUM_TEST,
            "num_runs_averaged": NUM_RUNS,
            "parameter_budget": PARAM_BUDGET,
            "max_plausible_accuracy": MAX_PLAUSIBLE_ACCURACY,
            "max_dev_test_gap": [MAX_DEV_MINUS_TEST, MAX_TEST_MINUS_DEV],
            "backbone_check": backbone_check,
            "per_method": per_method,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
