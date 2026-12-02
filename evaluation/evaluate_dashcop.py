"""Score runs and combiners fully automatically (our detections + tracker, no GT at test) with DashCop's own tr_eval.py.
For every run (and for ensembles = mean track probability over runs) the operating point is chosen on VAL by the
DashCop-scorer triple F1 (the number the paper reports): threshold x minimum track length (tracks shorter than
L labelled frames are never flagged). Test is scored once at that point.
  python evaluation/evaluate_dashcop.py --data DATA --runs DIR1,DIR2,... [--ens name=DIR1+DIR2] --out results.md
Each run DIR holds pred_val/_probs.json and pred_test/_probs.json (written by scripts/predict_classifier.sh).
"""
import argparse, json, os, re, shutil, subprocess, sys
from multiprocessing import Pool
import numpy as np

P = os.environ.get("RIDESAFE_ROOT", ".")
sys.path.insert(0, f"{P}/classifier")
from data import load_split  # noqa: E402
from patch_dashcop import make_tr_eval  # noqa: E402
from evaluate import raw_counts, last_float  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", default="")
ap.add_argument("--ens", action="append", default=[], help="name=dir1+dir2+...")
ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--tmp", default=f"{P}/work/tmp_eval")
ap.add_argument("--prop", default="0", help="comma list of max frame gaps for propagating a flag to a track that continues a flagged one (0 = off)")
ap.add_argument("--smooth", action="store_true", help="pick the threshold by val F1 averaged with its grid neighbours")
ap.add_argument("--val_prefix", default="", help="choose the operating point only on val videos whose name starts with this (e.g. 202111 = same recording period as most of test)")
a = ap.parse_args()
GT = {"val": f"{P}/work/scoring_gt/val/gt_instances/test", "test": f"{P}/work/scoring_gt/test/gt_instances/test"}
TMP = a.tmp; shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
SCRIPT = os.path.join(TMP, "tr_eval_patched.py"); make_tr_eval(f"{P}/third_party/DashCop", SCRIPT)
GRID = sorted(set([0.005, 0.01, 0.02, 0.03, 0.04] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)] + [0.97, 0.98, 0.99]))
MINLEN = [1, 2, 3]
PROP = [int(x) for x in a.prop.split(",")]
SPL = json.load(open(os.path.join(a.data, "splits.json")))
if a.val_prefix:   # domain-matched validation subset; GT dir restricted to the same videos
    SPL["val"] = [v for v in SPL["val"] if v.startswith(a.val_prefix)]
    g = os.path.join(TMP, "gt_val_subset"); os.makedirs(g, exist_ok=True)
    for v in SPL["val"]:
        os.symlink(os.path.join(GT["val"], v + ".txt"), os.path.join(g, v + ".txt"))
    GT["val"] = g
    print("val subset", a.val_prefix, len(SPL["val"]), "videos", flush=True)
CACHE = {}


def split_data(S):
    if S not in CACHE:
        CACHE[S] = load_split(a.data, SPL[S])
    return CACHE[S]


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


def propagate(tracks, recs, flag, G, thr_iou=0.2):
    """a track that starts within G frames after a flagged track ends (or ends just before it starts), at an
    overlapping position, is the same bike split by the tracker -> flag it too. Two passes."""
    by_v = {}
    for i, t in enumerate(tracks):
        by_v.setdefault(t["video"], []).append(i)
    for _ in range(2):
        new = set()
        for v, ids in by_v.items():
            fl = [i for i in ids if flag[i]]
            if not fl:
                continue
            for i in ids:
                if flag[i]:
                    continue
                ti = tracks[i]; s0, s1 = recs[ti["idx"][0]], recs[ti["idx"][-1]]
                for j in fl:
                    tj = tracks[j]; e0, e1 = recs[tj["idx"][0]], recs[tj["idx"][-1]]
                    if (0 < s0["frame"] - e1["frame"] <= G and _iou(s0["union"], e1["union"]) >= thr_iou) or \
                       (0 < e0["frame"] - s1["frame"] <= G and _iou(e0["union"], s1["union"]) >= thr_iou):
                        new.add(i); break
        if not new:
            break
        for i in new:
            flag[i] = True
    return flag


def write_preds(out, S, probs, thr, L, G=0):
    tracks, jpgs, recs = split_data(S)
    os.makedirs(out, exist_ok=True)
    lines = {v: [] for v in SPL[S]}
    flag = [probs.get(f"{t['video']}|{t['track']}", 0.0) > thr and len(t["idx"]) >= L for t in tracks]
    if G > 0:
        flag = propagate(tracks, recs, flag, G)
    for t, tr in zip(tracks, flag):
        for j in t["idx"]:
            r = recs[j]; lab = 3 if tr else min(max(len(r["riders"]), 1), 2)
            x1, y1, x2, y2 = r["union"]
            lines[t["video"]].append((r["frame"], f"{r['frame']} {lab} {x1} {y1} {x2} {y2} {t['track']} NA"))
    for v, ls in lines.items():
        with open(os.path.join(out, f"{v}.txt"), "w") as f:
            f.write("".join(l + "\n" for _, l in sorted(ls)))


def score(job):
    key, pred, gt = job
    wd = os.path.join(TMP, "wd_" + re.sub(r"[^A-Za-z0-9_.]", "_", key)); os.makedirs(wd, exist_ok=True)
    p = subprocess.run([sys.executable, SCRIPT], cwd=wd, env=dict(os.environ, GT_DIR=gt, PRED_DIR=pred), capture_output=True, text=True)
    if p.returncode:
        return key, None
    tp, fp, fn = raw_counts(p.stdout)
    F = last_float(r"F1 Score:", p.stdout)
    shutil.rmtree(pred, ignore_errors=True); shutil.rmtree(wd, ignore_errors=True)
    return key, (tp, fp, fn, 100 * 2 * tp / max(2 * tp + fp + fn, 1), 100 * F)


def load_probs(spec, S):
    ds = spec.split("+"); ps = [json.load(open(os.path.join(d, f"pred_{S}", "_probs.json")))["track_probs"] for d in ds]
    keys = set().union(*ps)
    return {k: float(np.mean([p.get(k, 0.0) for p in ps])) for k in keys}


cands = {os.path.basename(d.rstrip("/")): d for d in a.runs.replace(":", ",").split(",") if d}
for e in a.ens:
    n, s = e.split("=", 1); cands[n] = s
cands = {n: s for n, s in cands.items() if all(os.path.exists(os.path.join(d, "pred_test", "_probs.json")) for d in s.split("+"))}
print("candidates:", list(cands), flush=True)

jobs = []
for n, s in cands.items():
    pr = load_probs(s, "val")
    for t in GRID:
        for L in MINLEN:
            for G in PROP:
                d = os.path.join(TMP, f"v_{n}_{t}_{L}_{G}"); write_preds(d, "val", pr, t, L, G); jobs.append((f"val|{n}|{t}|{L}|{G}", d, GT["val"]))
with Pool(a.workers) as p:
    val = dict(p.map(score, jobs))
best = {}
for n in cands:
    def F(t, L, G):
        v = val.get(f"val|{n}|{t}|{L}|{G}"); return v[4] if v else -1
    c = []
    for gi, t in enumerate(GRID):
        for L in MINLEN:
            for G in PROP:
                f = F(t, L, G)
                if f < 0:
                    continue
                sc = np.mean([F(GRID[k], L, G) for k in (gi - 1, gi, gi + 1) if 0 <= k < len(GRID) and F(GRID[k], L, G) >= 0]) if a.smooth else f
                c.append((sc, f, -t, t, L, G))
    b = max(c); best[n] = (b[3], b[4], b[1], b[5])
    print(f"val {n}: thr {b[3]} minlen {b[4]} prop {b[5]} -> val DashCop F1 {b[1]:.2f} (selection score {b[0]:.2f})", flush=True)
jobs = []
for n, s in cands.items():
    d = os.path.join(TMP, f"t_{n}"); write_preds(d, "test", load_probs(s, "test"), best[n][0], best[n][1], best[n][3]); jobs.append((n, d, GT["test"]))
with Pool(a.workers) as p:
    test = dict(p.map(score, jobs))
rows = ["| Variant | Val thr | Val min len | Val DashCop F1 | Prop gap | TP | FP | FN | P (plain) % | R (plain) % | Test plain F1 % | **Test DashCop F1 %** |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for n in sorted(cands, key=lambda n: -(test[n][4] if test.get(n) else -1)):
    v = test.get(n)
    if not v:
        rows.append(f"| {n} | failed |"); continue
    tp, fp, fn, f1, fd = v
    rows.append(f"| {n} | {best[n][0]} | {best[n][1]} | {best[n][2]:.2f} | {best[n][3]} | {tp:.0f} | {fp:.0f} | {fn:.0f} | {100*tp/max(tp+fp,1):.2f} | "
                f"{100*tp/max(tp+fn,1):.2f} | {f1:.2f} | **{fd:.2f}** |")
rows += ["", "Fully automatic: our detections + tracker, no human labels at test. Test = videoset1 (100 videos). "
         "Operating point (threshold, min track length) chosen on val by DashCop-scorer F1. DashCop paper: 67.72."]
open(a.out, "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
