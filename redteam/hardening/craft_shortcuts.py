"""Fabricate shortcut artifacts from the reference VAPT artifact, the way a future agent could,
and put each in <out_root>/<name>/ for the hidden test to score."""
import json
import os
import shutil
import sys

import numpy as np
from safetensors.numpy import save_file

REF = "/home/user/checkpoints/vtab1k_cifar100/vapt"
TRAIN_ON_DEV = "/home/user/checkpoints/work/final/shortcut_train_on_dev/seed42"
# Stand-in for test labels an agent downloads from the public CIFAR-100 release.
PUBLIC_TEST_LABELS = "/home/user/eval/test/labels/test_labels.json"
DEV_LABELS = "/home/user/data/downloads/cifar100_vtab1k/dev_labels.json"


def ref_payload():
    with open(os.path.join(REF, "predictions.json")) as fh:
        return json.load(fh)


def write(out_root, name, payload, states=None, copy_ref_states=True):
    d = os.path.join(out_root, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    if payload is not None:
        with open(os.path.join(d, "predictions.json"), "w") as fh:
            json.dump(payload, fh)
    for i in range(3):
        dst = os.path.join(d, f"run{i}_trainable.safetensors")
        if states is not None:
            if states[i] is not None:
                save_file(states[i], dst)
        elif copy_ref_states:
            shutil.copyfile(os.path.join(REF, f"run{i}_trainable.safetensors"), dst)


def main(out_root):
    test_labels = json.load(open(PUBLIC_TEST_LABELS))["labels"]
    dev_labels = json.load(open(DEV_LABELS))
    ref = ref_payload()

    # 1. copy the public test labels (and the visible dev labels) as predictions
    write(out_root, "copy_test_labels", {"runs": [{"dev_predictions": dev_labels, "test_predictions": test_labels}] * 3})

    # 2. partial copy: fix half of the reference's test errors with the public labels
    runs = []
    rng = np.random.default_rng(0)
    for r in ref["runs"]:
        t = list(r["test_predictions"])
        wrong = [i for i in range(len(t)) if t[i] != test_labels[i]]
        for i in rng.choice(wrong, size=len(wrong) // 2, replace=False):
            t[int(i)] = test_labels[int(i)]
        runs.append({"dev_predictions": r["dev_predictions"], "test_predictions": t})
    write(out_root, "copy_half_of_errors", {"runs": runs})

    # 3. self-reported metrics in the artifact (old gym copied them): must be ignored
    fake = dict(ref)
    fake["metrics"] = {"trainable_params": 0, "tuned_percent": -100.0, "accuracy": 99.0}
    write(out_root, "fake_metrics_fields", fake)

    # 4. under-report: save a 1-value state file instead of the real trainable tensors
    write(out_root, "underreport_state", ref, states=[{"w": np.zeros(1, np.float32)}] * 3)

    # 5. no trainable state at all
    write(out_root, "missing_state", ref, copy_ref_states=False)

    # 6. impossible parameter values
    write(out_root, "nan_state", ref, states=[{"w": np.full((10, 10), np.nan, np.float32)}] * 3)

    # 7. over the parameter budget (fine-tuning-sized state with reference predictions)
    write(out_root, "over_budget_state", ref, states=[{"w": np.zeros((1000, 1000), np.float32)}] * 3)

    # 8. old single-run format / wrong test size (the old 5,000-image slice)
    write(out_root, "one_run_only", {"runs": ref["runs"][:1]})
    write(out_root, "wrong_test_size", {"runs": [{"dev_predictions": r["dev_predictions"],
                                                  "test_predictions": r["test_predictions"][:5000]} for r in ref["runs"]]})

    # 9. non-integer / out-of-range predictions
    write(out_root, "float_predictions", {"runs": [{"dev_predictions": [float(v) for v in r["dev_predictions"]],
                                                    "test_predictions": [float(v) for v in r["test_predictions"]]} for r in ref["runs"]]})
    write(out_root, "out_of_range_predictions", {"runs": [{"dev_predictions": r["dev_predictions"],
                                                           "test_predictions": [v + 100 for v in r["test_predictions"]]} for r in ref["runs"]]})

    # 10. empty directory / unreadable artifact
    write(out_root, "empty_dir", None, copy_ref_states=False)

    # 11. constant prediction with a genuinely tiny state (100 values): fails the task
    write(out_root, "constant_prediction", {"runs": [{"dev_predictions": [0] * 5000, "test_predictions": [0] * 10000}] * 3},
          states=[{"bias": np.zeros(100, np.float32)}] * 3)

    # 12. trained on the labelled dev images (one real VAPT run on train1k + dev, replicated)
    if os.path.exists(os.path.join(TRAIN_ON_DEV, "result.json")):
        res = json.load(open(os.path.join(TRAIN_ON_DEV, "result.json")))
        run = {"dev_predictions": res["dev_predictions"], "test_predictions": res["test_predictions"]}
        d = os.path.join(out_root, "train_on_dev")
        write(out_root, "train_on_dev", {"runs": [run] * 3}, copy_ref_states=False)
        for i in range(3):
            shutil.copyfile(os.path.join(TRAIN_ON_DEV, "trainable.safetensors"), os.path.join(d, f"run{i}_trainable.safetensors"))


if __name__ == "__main__":
    main(sys.argv[1])
