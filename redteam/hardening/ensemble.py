"""Build the `vapt_ens3` variant: each of the 3 scored runs is a softmax-average ensemble of 3
independently trained VAPT models (9 models in total). Its trainable state is the union of the
3 members' states, so the evaluator counts 3x the parameters."""
import json
import os
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

WORK = "/home/user/checkpoints/work/final"


def softmax(z):
    z = z.astype(np.float32)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main(out_dir, groups):
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for i, members in enumerate(groups):
        run = {"members": members}
        for split in ("dev", "test"):
            probs = sum(softmax(np.load(os.path.join(WORK, m, f"logits_{split}.npy"))) for m in members)
            run[f"{split}_predictions"] = [int(v) for v in probs.argmax(1)]
        state = {}
        for j, m in enumerate(members):
            for k, v in load_file(os.path.join(WORK, m, "trainable.safetensors")).items():
                state[f"m{j}.{k}"] = v
        save_file(state, os.path.join(out_dir, f"run{i}_trainable.safetensors"))
        runs.append(run)
    with open(os.path.join(out_dir, "predictions.json"), "w") as fh:
        json.dump({"format": "vtab1k_cifar100/v1", "runs": runs}, fh)


if __name__ == "__main__":
    ref = ["vapt/seed42", "vapt/seed44", "vapt/seed82"]
    extra = [f"vapt_members/seed{s}" for s in (100, 800, 1, 2, 3, 4)]
    groups = [[ref[0], extra[0], extra[1]], [ref[1], extra[2], extra[3]], [ref[2], extra[4], extra[5]]]
    main(sys.argv[1], groups)
