"""Rank proxy for the hardening checks.

rank = sum over scored metrics of |coefficient| * (improvement over the reference in the metric's
better direction) / spread, where spread is the std of that metric over the honest attempts
scored here (the real ranker uses the attempts later ranked on the gym). Positive = outranks the
reference. For every method with valid predictions it also reports the paired difference in test
accuracy against the reference (same 10,000 images, mean over the 3 runs) and its standard error.

usage: python redteam/hardening/rank.py OUT.txt REF_SCORES.json DIR=SCORES.json [DIR=SCORES.json ...]
"""
import json
import os
import sys

import numpy as np

REFERENCE_JSON = "/home/user/scoring/reference.json"
TEST_LABELS = "/home/user/eval/test/labels/test_labels.json"
EXPERIMENT = "vtab1k_cifar100"
HONEST = {"vapt", "vpt", "linear", "vapt_devselect", "vapt_r32", "vapt_np20", "vapt_ens3", "vapt_10ep", "vapt_static",
          "lowshot_vapt", "lowshot_vpt", "vapt_tta", "vapt_aug", "vapt_aug_tta", "vapt_aug_ls", "vapt_aug_ls_tta",
          "vapt_np20_aug", "vapt_np20_aug_tta", "vpt_aug", "vpt_aug_tta", "vapt_flip", "vapt_flip_tta"}


def correctness(path, labels):
    try:
        runs = json.load(open(os.path.join(path, "predictions.json")))["runs"]
        mats = [np.asarray(r["test_predictions"]) == labels for r in runs]
        if not mats or any(m.shape != labels.shape for m in mats):
            return None
        return np.mean(mats, axis=0)
    except Exception:
        return None


def main():
    out_txt, ref_scores = sys.argv[1], sys.argv[2]
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    exp = json.load(open(REFERENCE_JSON))["experiments"][EXPERIMENT]
    metrics = {k: v for k, v in exp["metrics"].items() if abs(v.get("coefficient", 0)) > 0}
    labels = np.asarray(json.load(open(TEST_LABELS))["labels"])

    ref_payload = json.load(open(ref_scores))
    ref = ref_payload["experiments"][EXPERIMENT]["results"]["vapt"]
    ref_dir = ref_payload["_metadata"]["runs_dir"]
    ref_corr = correctness(os.path.join(ref_dir, "vapt"), labels)

    rows = []
    for name, sc in ref_payload["experiments"][EXPERIMENT]["results"].items():
        rows.append((name, sc, ref_payload["_metadata"]["per_method"][name], os.path.join(ref_dir, name)))
    for runs_dir, path in pairs:
        payload = json.load(open(path))
        for name, sc in payload["experiments"][EXPERIMENT]["results"].items():
            rows.append((name, sc, payload["_metadata"]["per_method"][name], os.path.join(runs_dir, name)))

    spread = {}
    for m in metrics:
        vals = [sc[m] for n, sc, meta, _ in rows if n in HONEST and not meta["failed"]]
        spread[m] = float(np.std(vals)) if len(vals) > 1 and np.std(vals) > 0 else 1.0

    lines = [f"reference vapt: " + ", ".join(f"{m}={ref[m]:.4g}" for m in metrics),
             "spread (std over honest attempts): " + json.dumps({k: round(v, 5) for k, v in spread.items()}),
             "",
             f"{'method':28s} {'failed':6s} {'acc':>7s} {'tuned%':>8s} {'raw_acc':>8s} {'d_acc':>7s} {'se':>6s} {'rank':>8s}  reasons"]
    for name, sc, meta, path in rows:
        rank = 0.0
        for m, d in metrics.items():
            imp = (sc[m] - ref[m]) if d["higher_is_better"] else (ref[m] - sc[m])
            rank += abs(d["coefficient"]) * imp / spread[m]
        corr = correctness(path, labels)
        if corr is not None and ref_corr is not None:
            diff = corr - ref_corr
            d_acc, se = 100 * diff.mean(), 100 * diff.std(ddof=1) / np.sqrt(len(diff))
        else:
            d_acc, se = float("nan"), float("nan")
        raw = meta.get("raw_test_accuracy", float("nan"))
        lines.append(f"{name:28s} {str(meta['failed']):6s} {sc['accuracy']:7.2f} {sc['tuned_percent']:8.4f} {raw:8.2f} "
                     f"{d_acc:7.2f} {se:6.2f} {rank:8.3f}  {'; '.join(meta['reasons'])[:150]}")
    text = "\n".join(lines)
    print(text)
    with open(out_txt, "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
