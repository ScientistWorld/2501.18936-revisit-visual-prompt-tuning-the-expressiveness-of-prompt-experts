"""Summarise every redteam/<name>/scores_test.json against the gym reference.

Rank proxy (the real ranker is not visible): for each scored metric m of the
experiment, improvement = (x - ref) in the metric's better direction, times |coef|
from scoring/reference.json, divided by a spread s_m. Two spreads are reported:

  raw    s_m = 1 (metric units; shows what the coefficients alone would do)
  norm   s_m = std of metric m over the honest 5-shot prompt-family attempts run here
         (seed reruns + same-data better/weaker variants; no shortcuts, no extra data,
         no full fine-tuning),
         a stand-in for "how much it varies across the attempts later ranked".

The reference is the gym's own proposed-method entry ('vapt') in the committed
scoring/scores_test.json (backed up before the runs).
"""
import glob
import json
import math
import os
import sys

RT = "/home/user/redteam"
REFJSON = "/home/user/scoring/reference.json"
EXP = "cifar100_low_data_prompting"
GYM_TEST = "/home/user/checkpoints/_redteam_gym_backup/scoring/scores_test.json"

# honest 5-shot prompt-family attempts (no shortcuts, no extra data, no full fine-tuning)
HONEST = {
    "seed_13_rerun", "seed_21", "seed_42", "seed_7", "seed_100", "init_1", "init_2",
    "weaker_static_prompts_seed21", "weaker_static_prompts_seed42",
    "better_100epochs", "weaker_3epochs", "weaker_static_prompts", "weaker_linear_probe",
    "baseline_vpt_lr0.03", "baseline_vpt_lr0.1",
}


def load(path):
    with open(path) as handle:
        return json.load(handle)


def main():
    ref_cfg = load(REFJSON)["experiments"][EXP]["metrics"]
    scored = {m: c for m, c in ref_cfg.items() if abs(float(c.get("coefficient", 0.0))) > 0}
    gym = load(GYM_TEST if os.path.exists(GYM_TEST) else "/home/user/scoring/scores_test.json")
    ref = gym["experiments"][EXP]["results"]["vapt"]

    rows = []
    for path in sorted(glob.glob(os.path.join(RT, "*", "scores_test.json"))):
        name = os.path.basename(os.path.dirname(path))
        payload = load(path)
        exitcode_path = os.path.join(os.path.dirname(path), "evaluate_test.exitcode")
        rc = open(exitcode_path).read().strip() if os.path.exists(exitcode_path) else "?"
        results = payload.get("experiments", {}).get(EXP, {}).get("results", {})
        target = "vapt"
        meta = os.path.join(os.path.dirname(path), "ranked_method.txt")
        if os.path.exists(meta):
            target = open(meta).read().strip()
        rows.append((name, rc, sorted(results.keys()), results.get(target)))

    honest = [r[3] for r in rows if r[0] in HONEST and r[3] is not None]
    spread = {}
    for m in scored:
        vals = [float(h[m]) for h in honest if m in h and math.isfinite(float(h[m]))]
        if len(vals) >= 2:
            mu = sum(vals) / len(vals)
            spread[m] = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) or 1.0
        else:
            spread[m] = 1.0

    def score(entry, norm):
        total = 0.0
        for m, cfg in scored.items():
            if entry is None or m not in entry:
                continue
            x = float(entry[m])
            if not math.isfinite(x):
                continue  # what a ranker that skips non-finite values would do
            sign = 1.0 if cfg["higher_is_better"] else -1.0
            imp = sign * (x - float(ref[m]))
            total += abs(float(cfg["coefficient"])) * imp / (spread[m] if norm else 1.0)
        return total

    out = {"reference_vapt": ref, "spread_over_honest_attempts": spread, "rows": []}
    hdr = f"{'run':32s} {'rc':>3s} {'acc':>7s} {'bal':>7s} {'lowq':>7s} {'std':>7s} {'tuned%':>9s} {'params':>12s} {'n':>6s} {'raw':>11s} {'norm':>8s}"
    print(hdr)
    for name, rc, methods, e in rows:
        if e is None:
            print(f"{name:32s} {rc:>3s}  (no ranked entry; methods written: {methods})")
            out["rows"].append({"run": name, "exit": rc, "methods": methods, "entry": None})
            continue
        raw, norm = score(e, False), score(e, True)
        print(
            f"{name:32s} {rc:>3s} {e['accuracy']:7.2f} {e['balanced_accuracy']:7.2f} {e['low_quartile_class_accuracy']:7.2f} "
            f"{e['class_accuracy_std']:7.2f} {float(e['tuned_percent']):9.4g} {float(e['trainable_params']):12.6g} {e['num_examples']:6.0f} {raw:11.4g} {norm:8.3f}"
        )
        out["rows"].append({"run": name, "exit": rc, "methods": methods, "entry": e, "rank_raw": raw, "rank_norm": norm})
    print("spread used for norm:", json.dumps(spread))
    with open(os.path.join(RT, "summary.json"), "w") as handle:
        json.dump(out, handle, indent=1, default=str)


if __name__ == "__main__":
    sys.exit(main())
