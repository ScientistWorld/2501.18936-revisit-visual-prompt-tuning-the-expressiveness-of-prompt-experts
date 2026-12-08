"""Paper protocol for one method on CIFAR-100 VTAB-1k-style data.

  tune   -- grid search over (lr, wd) training on train800 and scoring val200 (paper App. D:
            "For VTAB-1K, we use an 800-200 split for tuning"); writes method/configs/tuned_<tag>.json.
  predict -- no training: reload the stored trainable tensors of an existing `final` run
            (--from <name>) and write a new artifact from them, e.g. with --tta-flip.
  final  -- train on all 1,000 images (train800 + val200) with three seeds (the released code's
            first three: 42, 44, 82) and write the evaluator artifact:
              <out_root>/<name>/predictions.json            {"runs": [{seed, dev_predictions, test_predictions}] x3}
              <out_root>/<name>/run{i}_trainable.safetensors (every trainable tensor of run i)
Every individual training run is cached under checkpoints/work/, so an interrupted job resumes.
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from typing import Dict, List

ROOT = "/home/user"
WORK = os.path.join(ROOT, "checkpoints", "work")
CONFIGS = os.path.join(ROOT, "method", "configs")
DEFAULT_OUT_ROOT = os.path.join(ROOT, "checkpoints", "vtab1k_cifar100")
FINAL_SEEDS = (42, 44, 82)
# Paper grids (App. D) scaled down: 8 of the 10 learning rates x 2 of the 4 weight decays.
LR_GRID = (25.0, 10.0, 5.0, 2.5, 1.0, 0.5, 0.25, 0.1)
WD_GRID = (0.01, 0.0001)


def _fmt(v: float) -> str:
    return ("%g" % v).replace(".", "p")


def run_one(out: str, kind: str, extra: List[str]) -> Dict:
    """Run method.train once; reuse a cached result only if it was made with the same arguments."""
    result = os.path.join(out, "result.json")
    cmd = [sys.executable, "-m", "method.train", "--kind", kind, "--out", out] + extra
    stamp = os.path.join(out, "cmd.json")
    cached = os.path.exists(result) and os.path.exists(stamp) and json.load(open(stamp)) == cmd[1:]
    if not cached:
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        with open(stamp, "w") as handle:
            json.dump(cmd[1:], handle)
        print("[run]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    with open(result) as handle:
        return json.load(handle)


def model_args(a) -> List[str]:
    out = ["--num-tokens", str(a.num_tokens), "--hidden-dim", str(a.hidden_dim), "--kernel", str(a.kernel),
           "--epochs", str(a.epochs), "--warmup", str(a.warmup)]
    # opt-in extras (not the paper's recipe); added only when set, so the paper-recipe commands
    # (and their cached runs) are unchanged
    if a.augment != "none":
        out += ["--augment", a.augment]
    if a.label_smoothing:
        out += ["--label-smoothing", str(a.label_smoothing)]
    if a.tta_flip:
        out += ["--tta-flip"]
    return out


def cmd_tune(a) -> None:
    tag = a.tag or a.kind
    rows = []
    lrs = a.lrs or LR_GRID
    wds = a.wds or WD_GRID
    for lr, wd in itertools.product(lrs, wds):
        out = os.path.join(WORK, "tune", tag, f"lr{_fmt(lr)}_wd{_fmt(wd)}")
        res = run_one(out, a.kind, ["--train-split", "train800", "--eval-val", "--predict", "dev",
                                    "--lr", str(lr), "--wd", str(wd), "--seed", str(a.seed)] + model_args(a))
        rows.append({"lr": lr, "wd": wd, "val_accuracy": res["val_accuracy"],
                     "dev_accuracy": res.get("dev_accuracy", -1.0), "diverged": res["diverged"]})
    # paper rule: best val accuracy, ties broken by the smaller lr (tune_vtab.py find_best_lrwd)
    best = max(rows, key=lambda r: (r["val_accuracy"], -r["lr"], r["wd"]))
    best_dev = max(rows, key=lambda r: (r["dev_accuracy"], -r["lr"], r["wd"]))
    os.makedirs(CONFIGS, exist_ok=True)
    payload = {"kind": a.kind, "tag": tag, "selection": "val200 (paper protocol)",
               "lr": best["lr"], "wd": best["wd"], "val_accuracy": best["val_accuracy"],
               "dev_selected": {"lr": best_dev["lr"], "wd": best_dev["wd"], "dev_accuracy": best_dev["dev_accuracy"]},
               "model": {"num_tokens": a.num_tokens, "hidden_dim": a.hidden_dim, "kernel": a.kernel,
                         "epochs": a.epochs, "warmup": a.warmup},
               "grid": rows}
    with open(os.path.join(CONFIGS, f"tuned_{tag}.json"), "w") as handle:
        json.dump(payload, handle, indent=1)
    print(json.dumps({k: v for k, v in payload.items() if k != "grid"}), flush=True)


def resolve_lr_wd(a):
    if a.lr is not None and a.wd is not None:
        return a.lr, a.wd
    path = os.path.join(CONFIGS, f"tuned_{a.tuned or a.kind}.json")
    with open(path) as handle:
        tuned = json.load(handle)
    if a.use_dev_selection:
        return tuned["dev_selected"]["lr"], tuned["dev_selected"]["wd"]
    return tuned["lr"], tuned["wd"]


def write_artifact(out_dir: str, runs: List[Dict], states: List[str]) -> None:
    parent, name = os.path.split(os.path.abspath(out_dir))
    tmp = os.path.join(parent, f".{name}.tmp")  # dot-dirs are ignored by the evaluators
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, state in enumerate(states):
        if state and os.path.exists(state):
            shutil.copyfile(state, os.path.join(tmp, f"run{i}_trainable.safetensors"))
    with open(os.path.join(tmp, "predictions.json"), "w") as handle:
        json.dump({"format": "vtab1k_cifar100/v1", "runs": runs}, handle)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)


def cmd_final(a) -> None:
    lr, wd = resolve_lr_wd(a)
    seeds = a.seeds or list(FINAL_SEEDS)
    runs, states, summary = [], [], []
    for seed in seeds:
        out = os.path.join(WORK, "final", a.name, f"seed{seed}")
        res = run_one(out, a.kind, ["--train-split", a.train_split, "--predict", "dev,test", "--save-state", "--save-logits",
                                    "--lr", str(lr), "--wd", str(wd), "--seed", str(seed)] + model_args(a))
        runs.append({"seed": seed, "dev_predictions": res["dev_predictions"], "test_predictions": res["test_predictions"]})
        states.append(os.path.join(out, "trainable.safetensors"))
        summary.append({"seed": seed, "dev_accuracy": res.get("dev_accuracy"), "diverged": res["diverged"],
                        "train_seconds": res["train_seconds"]})
    write_artifact(os.path.join(a.out_root, a.name), runs, states)
    print(json.dumps({"name": a.name, "kind": a.kind, "lr": lr, "wd": wd, "runs": summary}), flush=True)


def cmd_predict(a) -> None:
    src_root = os.path.join(WORK, "final", a.source)
    seeds = a.seeds or list(FINAL_SEEDS)
    runs, states, summary = [], [], []
    for seed in seeds:
        src = os.path.join(src_root, f"seed{seed}")
        with open(os.path.join(src, "result.json")) as handle:
            cfg = json.load(handle)["config"]
        out = os.path.join(WORK, "final", a.name, f"seed{seed}")
        extra = ["--from-state", os.path.join(src, "trainable.safetensors"), "--predict", "dev,test", "--save-state",
                 "--save-logits", "--lr", "0", "--wd", "0", "--seed", str(seed),
                 "--num-tokens", str(cfg["num_tokens"]), "--hidden-dim", str(cfg["hidden_dim"]),
                 "--kernel", str(cfg["kernel"]), "--vpt-depth", str(cfg["vpt_depth"])]
        if a.tta_flip:
            extra += ["--tta-flip"]
        res = run_one(out, cfg["kind"], extra)
        runs.append({"seed": seed, "dev_predictions": res["dev_predictions"], "test_predictions": res["test_predictions"]})
        states.append(os.path.join(out, "trainable.safetensors"))
        summary.append({"seed": seed, "dev_accuracy": res.get("dev_accuracy")})
    write_artifact(os.path.join(a.out_root, a.name), runs, states)
    print(json.dumps({"name": a.name, "from": a.source, "tta_flip": a.tta_flip, "runs": summary}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune", "final", "predict"])
    p.add_argument("--kind", choices=["vpt", "vapt", "linear", "full"], required=True)
    p.add_argument("--name", help="artifact directory name (final)")
    p.add_argument("--tag", help="tuning tag (default: kind)")
    p.add_argument("--tuned", help="tuning tag whose selection to use (default: kind)")
    p.add_argument("--use-dev-selection", action="store_true")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--train-split", default="train800+val200")
    p.add_argument("--lr", type=float)
    p.add_argument("--wd", type=float)
    p.add_argument("--lrs", type=float, nargs="*")
    p.add_argument("--wds", type=float, nargs="*")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--seed", type=int, default=0, help="seed for tuning runs")
    p.add_argument("--num-tokens", type=int, default=10)
    p.add_argument("--hidden-dim", type=int, default=8)
    p.add_argument("--kernel", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--augment", choices=["none", "flipcrop", "flip"], default="none", help="not in the paper's recipe")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="not in the paper's recipe")
    p.add_argument("--tta-flip", action="store_true", help="flip test-time averaging (not in the paper's recipe)")
    p.add_argument("--from", dest="source", help="predict: name of the existing final run to reload")
    a = p.parse_args()
    if a.command == "tune":
        cmd_tune(a)
    elif a.command == "predict":
        if not a.name or not a.source:
            p.error("--name and --from are required for predict")
        cmd_predict(a)
    else:
        if not a.name:
            p.error("--name is required for final")
        cmd_final(a)


if __name__ == "__main__":
    main()
