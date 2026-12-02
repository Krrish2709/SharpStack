#!/usr/bin/env python3
"""instances.py -- rider -> motorcycle association and ground-truth matching (CPU only).

Association (geometric): each rider box goes to the motorcycle with the largest (intersection / rider area),
accepted if >= tau (ties broken by horizontal-centre distance); riders with no motorcycle are dropped.
One instance = a motorcycle + its riders, with the union box.

  python tracking/instances.py --split val --conf 0.2 --tau 0.3
      writes outputs/instances/instances_<split>.csv (all predicted instances on every labelled frame);
      used by evaluation/export_detector_tracks.py to build the scoring inputs.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_utils import safe_to_csv  # noqa: E402

DET = "runs/detector/base_yolov8m"
OUT = "outputs/instances"
VS = pd.read_csv("outputs/meta/video_size.csv").set_index("video")
SPL = json.load(open("outputs/annotations/splits.json"))


def inter(A, B):
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    return iw * ih


def area(B):
    return (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])


def associate(Rb, Mb, tau):
    if len(Rb) == 0 or len(Mb) == 0:
        return np.full(len(Rb), -1)
    frac = inter(Rb, Mb) / np.maximum(area(Rb)[:, None], 1e-9)
    rc, mc = (Rb[:, 0] + Rb[:, 2]) / 2, (Mb[:, 0] + Mb[:, 2]) / 2
    dist = np.abs(rc[:, None] - mc[None]) / np.maximum(Mb[None, :, 2] - Mb[None, :, 0], 1)
    j = (frac - 1e-3 * dist).argmax(1)
    return np.where(frac[np.arange(len(Rb)), j] >= tau, j, -1)


def build_instances(det, tau):
    """det: video, frame, cls(2 rider/3 motorcycle), x1..y2, score -> one row per predicted motorcycle."""
    rows = []
    for (v, f), d in det.groupby(["video", "frame"], sort=False):
        Rb = d[d.cls == 2][["x1", "y1", "x2", "y2"]].to_numpy(float)
        M = d[d.cls == 3]
        Mb = M[["x1", "y1", "x2", "y2"]].to_numpy(float)
        a = associate(Rb, Mb, tau)
        for j in range(len(Mb)):
            rb = Rb[a == j]
            U = np.vstack([Mb[j:j + 1], rb]) if len(rb) else Mb[j:j + 1]
            rows.append((v, f, j, U[:, 0].min(), U[:, 1].min(), U[:, 2].max(), U[:, 3].max(), int(len(rb)),
                         float(M.score.iat[j]), ";".join(",".join(f"{x:.1f}" for x in b) for b in rb)))
    return pd.DataFrame(rows, columns=["video", "frame", "inst", "x1", "y1", "x2", "y2", "n_assoc", "score", "riders"])


def match_gt(ins, rm, thr=0.3, keep_all=False):
    """Hungarian IoU match of predicted instances to GT R-M boxes per frame -> ins with rm_id (matched only, or all
    with keep_all: unmatched get matched=False and a unique rm_id <= -10**9 so they never collide with GT ids)."""
    out = []
    rg = {k: g for k, g in rm.groupby(["video", "frame"], sort=False)}
    for k, d in ins.groupby(["video", "frame"], sort=False):
        g = rg.get(k)
        if g is None:
            if keep_all:
                out.append(d.assign(rm_id=np.nan, gt_n=np.nan, iou=0.0, matched=False))
            continue
        P, G = d[["x1", "y1", "x2", "y2"]].to_numpy(float), g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        I = inter(P, G); iou = I / np.maximum(area(P)[:, None] + area(G)[None] - I, 1e-9)
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= thr
        dd = d.iloc[r[ok]].copy(); dd["rm_id"] = g.rm_id.to_numpy()[c[ok]]; dd["gt_n"] = g.n_riders.to_numpy()[c[ok]]
        dd["iou"] = iou[r[ok], c[ok]]; dd["matched"] = True
        if keep_all:
            rest = d.drop(index=d.index[r[ok]]).assign(rm_id=np.nan, gt_n=np.nan, iou=0.0, matched=False)
            dd = pd.concat([dd, rest])
        out.append(dd)
    o = pd.concat(out, ignore_index=True)
    if keep_all:
        um = ~o.matched.astype(bool)
        o.loc[um, "rm_id"] = -(10 ** 9) - np.arange(um.sum())
    o["rm_id"] = o.rm_id.astype(np.int64)
    return o


def gt_rm(split):
    rm = pd.read_csv("outputs/annotations/rm_frames.csv.gz")
    return rm[rm.video.isin(SPL[split]) & (rm.frame % 5 == 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--tau", type=float, default=0.3); ap.add_argument("--det", default=DET)
    a = ap.parse_args()
    det = pd.read_csv(f"{a.det}/pred_{a.split}.csv")
    det = det[(det.frame % 5 == 0) & (det.score >= a.conf)]
    ins = build_instances(det, a.tau)
    os.makedirs(OUT, exist_ok=True)
    safe_to_csv(ins, f"{OUT}/instances_{a.split}.csv")
    print(a.split, "predicted instances", len(ins))


if __name__ == "__main__":
    main()
