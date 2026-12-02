"""Export our own detections as DashCop-format rider-motorcycle tracks (<video>_data.txt), one file per video.
Used only to build the scoring inputs (work/scoring_gt): classifier/prepare.py reads these files and writes the
ground-truth instances that DashCop's tr_eval.py scores against.

  --mode B  instances from outputs/instances/instances_<split>.csv (detector conf 0.2, association 0.3),
            motorcycle tracks from Ultralytics ByteTrack; track id = ByteTrack id. No ground truth used.
  --mode A  same instances matched to the ground-truth boxes per frame (Hungarian IoU >= 0.3); track id = GT track.
Run from the repository root:  python evaluation/export_detector_tracks.py --split val --mode B --out DIR
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "tracking")
import instances as N  # noqa: E402  (match_gt, gt_rm, SPL, VS)

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True); ap.add_argument("--mode", choices=["A", "B"], required=True)
ap.add_argument("--out", required=True); ap.add_argument("--conf", type=float, default=0.2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
vids = N.SPL[a.split]
ins = pd.read_csv(f"outputs/instances/instances_{a.split}.csv")
ins = ins[ins.video.isin(vids)]


def dc_id(x):
    x = int(x)
    return x if x >= 0 else 10_000_000 + (-x - 1)


if a.mode == "A":
    m = N.match_gt(ins, N.gt_rm(a.split))
    m["tid"] = m.rm_id.map(dc_id)
    rows = m
else:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.engine.results import Boxes
    TA = IterableSimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                                 track_buffer=30, match_thresh=0.8, fuse_score=True)
    det = pd.read_csv(f"runs/detector/base_yolov8m/pred_{a.split}.csv")
    det = det[(det.frame % 5 == 0) & (det.score >= a.conf) & det.video.isin(vids)]
    out = []
    for v in vids:
        W, H = int(N.VS.W[v]), int(N.VS.H[v])
        dv = det[det.video == v]
        if not len(dv):
            continue
        frames = list(range(0, int(dv.frame.max()) + 1, 5))
        ig = {f: g.reset_index(drop=True) for f, g in ins[ins.video == v].groupby("frame")}
        tr = BYTETracker(TA, frame_rate=6)
        for f in frames:
            b = dv[(dv.frame == f) & (dv.cls == 3)][["x1", "y1", "x2", "y2", "score"]].to_numpy(float)
            data = np.hstack([b, np.zeros((len(b), 1))]) if len(b) else np.zeros((0, 6))
            t = tr.update(Boxes(data, (H, W)), None)
            g = ig.get(f)
            for x in (t if len(t) else []):
                j, tid = int(x[7]), int(x[4])        # instance index <-> detection index
                if g is None or j >= len(g):
                    continue
                r = g.iloc[j].to_dict(); r["tid"] = tid; out.append(r)
    rows = pd.DataFrame(out)

n_m = n_r = 0
for v in vids:
    g = rows[rows.video == v] if len(rows) else rows
    with open(os.path.join(a.out, f"{v}_data.txt"), "w") as f:
        f.write(f"{int(N.VS.W[v])} {int(N.VS.H[v])}\n")
        for r in g.itertuples(index=False):
            f.write(f"{r.frame} 1 {r.x1} {r.y1} {r.x2} {r.y2} {r.tid} {r.tid}\n"); n_m += 1
            if isinstance(r.riders, str) and r.riders:
                for rb in r.riders.split(";"):
                    x1, y1, x2, y2 = rb.split(",")
                    f.write(f"{r.frame} 0 {x1} {y1} {x2} {y2} -1 {r.tid}\n"); n_r += 1
print(f"mode {a.mode} {a.split}: {len(vids)} videos, {n_m} instance boxes, {n_r} rider boxes, "
      f"{rows.groupby(['video', 'tid']).ngroups if len(rows) else 0} tracks -> {a.out}")
