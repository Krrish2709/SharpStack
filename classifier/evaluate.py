"""Step 4: score every method with DashCop's own tr_eval.py on the same test videos.

Usage: python evaluate.py --dashcop DIR --gt_dir DIR --out results.md name1=pred_dir1 name2=pred_dir2 ...
Runs named like 'gnn_seed0', 'gnn_seed1' are also summarised as mean ± std under 'gnn'."""
import argparse, glob, os, re, shutil, subprocess, sys, tempfile
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patch_dashcop import make_tr_eval


def last_float(pattern, text):
    m = re.findall(r"^" + pattern + r"\s*([-+0-9.eEnaN]+)", text, flags=re.M)
    return float(m[-1]) if m else float("nan")


def raw_counts(text):
    """Raw (un-normalised) confusion matrix printed by tr_eval.py -> plain track-level TP/FP/FN."""
    tail = text[text.rfind("total_instances_TR_violation:"):]
    nums = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", tail.split("\n", 1)[1])[:9]
    c = np.array([float(x) for x in nums]).reshape(3, 3)
    return c[1, 1], c[1, 0] + c[1, 2], c[0, 1] + c[2, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dashcop", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+", help="name=pred_dir")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)

    gt_files = {os.path.basename(p) for p in glob.glob(os.path.join(a.gt_dir, "*.txt"))}
    common = set(gt_files)
    for name, d in runs.items():
        have = {os.path.basename(p) for p in glob.glob(os.path.join(d, "*.txt"))}
        missing = common - have
        if missing:
            print(f"[warn] {name}: no prediction file for {len(missing)} videos (excluded for ALL methods)")
        common &= have
    print(f"evaluating {len(common)} test videos (same set for every method)")

    root = tempfile.mkdtemp(prefix="dashcop_eval_")
    gt_common = os.path.join(root, "gt")
    os.makedirs(gt_common)
    for f in common:
        os.symlink(os.path.abspath(os.path.join(a.gt_dir, f)), os.path.join(gt_common, f))
    script = os.path.join(root, "tr_eval_patched.py")
    make_tr_eval(a.dashcop, script)

    res = {}
    log_dir = os.path.splitext(a.out)[0] + "_logs"
    os.makedirs(log_dir, exist_ok=True)
    for name, d in runs.items():
        wd = os.path.join(root, name); os.makedirs(wd)
        env = dict(os.environ, GT_DIR=gt_common, PRED_DIR=os.path.abspath(d))
        p = subprocess.run([sys.executable, script], cwd=wd, env=env, capture_output=True, text=True)
        open(os.path.join(log_dir, f"{name}.log"), "w").write(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            print(f"[error] {name}: tr_eval failed, see {log_dir}/{name}.log\n{p.stderr[-2000:]}")
            continue
        P, R, F = (last_float(r"Precision:", p.stdout), last_float(r"Recall:", p.stdout), last_float(r"F1 Score:", p.stdout))
        tp, fp, fn = raw_counts(p.stdout)
        res[name] = (100 * P, 100 * R, 100 * F, tp, fp, fn)
        print(f"{name:28s} P {100*P:6.2f}  R {100*R:6.2f}  F1 {100*F:6.2f}   raw TP {tp:.0f} FP {fp:.0f} FN {fn:.0f}")
    shutil.rmtree(root, ignore_errors=True)

    rows = ["| Method | Precision % | Recall % | F1 % | TP | FP | FN |", "|---|---|---|---|---|---|---|",
            "| DashCop TR classifier (paper, Table 4) | 69.22 | 66.29 | 67.72 | | | |"]
    for name, (P, R, F, tp, fp, fn) in res.items():
        rows.append(f"| {name} | {P:.2f} | {R:.2f} | {F:.2f} | {tp:.0f} | {fp:.0f} | {fn:.0f} |")
    groups = defaultdict(list)
    for name, v in res.items():
        m = re.match(r"(.+)_seed\d+$", name)
        if m:
            groups[m.group(1)].append(v)
    if groups:
        rows += ["", "| Method (mean ± std over seeds) | Precision % | Recall % | F1 % | seeds |", "|---|---|---|---|---|"]
        for g, vs in groups.items():
            v = np.array(vs)[:, :3]
            rows.append(f"| {g} | {v[:,0].mean():.2f} ± {v[:,0].std():.2f} | {v[:,1].mean():.2f} ± {v[:,1].std():.2f} | "
                        f"{v[:,2].mean():.2f} ± {v[:,2].std():.2f} | {len(vs)} |")
    rows += ["", f"Test videos evaluated: {len(common)}. P/R/F1 are tr_eval.py's own (column-normalised) numbers, "
             "comparable to the paper's Table 4; TP/FP/FN are the raw triple-riding track counts behind them."]
    open(a.out, "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
