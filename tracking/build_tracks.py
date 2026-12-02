"""Tracks and crops for the track classifiers.
Detections (rider + motorcycle, conf 0.2) -> rider-motorcycle instances (association threshold --tau) -> tracks
(ByteTrack or BoT-SORT on the motorcycle box or on the union box) -> crops in the classifier's format.
Per-frame label = rider count of the ground-truth instance the predicted instance matches (Hungarian IoU >= 0.3),
-1 if unmatched (a false positive, kept as a negative). Train / val / test tracks are all built the same automatic
way; ground truth is used only for labels.
  python tracking/build_tracks.py --split train --size 288 --out DIR --workers 16
Tracker options: --track_on union (track the rider+motorcycle union box), --buffer N (frames a lost track is kept),
--match T (ByteTrack match threshold on 1 - IoU; larger = links boxes with less overlap), --tracker botsort.
"""
import argparse, json, os, pickle, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, "tracking"); sys.path.insert(0, "classifier")
import instances as N
from common import expand_box

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=288); ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--conf", type=float, default=0.2); ap.add_argument("--tau", type=float, default=0.3)
ap.add_argument("--rconf", type=float, default=None, help="separate (lower) confidence for rider detections")
ap.add_argument("--buffer", type=int, default=30); ap.add_argument("--match", type=float, default=0.8)
ap.add_argument("--track_on", default="moto", choices=["moto", "union"])
ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort"], help="botsort = ByteTrack + camera-motion compensation (GMC on the frame images)")
ap.add_argument("--det", default="runs/detector/base_yolov8m", help="detector run folder with pred_<split>.csv")
ap.add_argument("--tracks_only", action="store_true", help="write tracks csv, no crops (fast tracker sweeps)")
ap.add_argument("--records_only", action="store_true", help="pkl with records but no image crops (oracle scoring of front-end variants)")
ap.add_argument("--gt_tracks", action="store_true", help="sanity check: instances matched to GT rider-motorcycle boxes, track id = GT track (unmatched dropped)")
a = ap.parse_args()
VM = json.load(open("work/prepared/video_map.json"))


_DG, _SPLIT = None, None


def track_video(job):
    """Track one video's instances. ByteTrack, or BoT-SORT with GMC (sparse optical flow on the frame image, resized to
    native resolution so the estimated camera motion is in the same pixel frame as the boxes)."""
    import cv2
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.engine.results import Boxes
    v, iv = job
    W, H = int(N.VS.W[v]), int(N.VS.H[v])
    TA = IterableSimpleNamespace(tracker_type=a.tracker, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                                 track_buffer=a.buffer, match_thresh=a.match, fuse_score=True,
                                 gmc_method="sparseOptFlow", proximity_thresh=0.5, appearance_thresh=0.25, with_reid=False, model="auto")
    if a.tracker == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT
        tr = BOTSORT(TA, frame_rate=6)
    else:
        from ultralytics.trackers.byte_tracker import BYTETracker
        tr = BYTETracker(TA, frame_rate=6)
    ig = {f: g.reset_index(drop=True) for f, g in iv.groupby("frame")}
    out = []
    for f in range(0, int(iv.frame.max()) + 1, 5):
        g = ig.get(f)
        if a.track_on == "union":
            b = g[["x1", "y1", "x2", "y2", "score"]].to_numpy(float) if g is not None else np.zeros((0, 5))
        else:  # motorcycle detections, in the same order as build_instances' instance index 
            dm = _DG.get((v, f))
            b = dm[["x1", "y1", "x2", "y2", "score"]].to_numpy(float) if dm is not None else np.zeros((0, 5))
        data = np.hstack([b, np.zeros((len(b), 1))]) if len(b) else np.zeros((0, 6))
        img = None
        if a.tracker == "botsort":
            im = cv2.imread(f"outputs/frames/images/{_SPLIT}/{v}_{f:05d}.jpg")
            img = cv2.resize(im, (W, H)) if im is not None else np.zeros((H, W, 3), np.uint8)
        t = tr.update(Boxes(data, (H, W)), img)
        for x in (t if len(t) else []):
            j, tid = int(x[7]), int(x[4])
            if g is None or j >= len(g):
                continue
            r = g.iloc[j].to_dict(); r["tid"] = tid; out.append(r)
    return out


def tracks_for(split):
    vids = N.SPL[split]
    det = pd.read_csv(f"{a.det}/pred_{split}.csv")
    rc = a.conf if a.rconf is None else a.rconf
    det = det[(det.frame % 5 == 0) & det.video.isin(vids) & (((det.cls == 3) & (det.score >= a.conf)) | ((det.cls == 2) & (det.score >= rc)))]
    ins = N.build_instances(det, a.tau)
    global _DG, _SPLIT
    _DG = {k: g for k, g in det[det.cls == 3].groupby(["video", "frame"])}; _SPLIT = split
    with Pool(a.workers) as p:
        parts = p.map(track_video, [(v, iv) for v, iv in ins.groupby("video")])
    rows = pd.DataFrame([r for part in parts for r in part])
    if a.gt_tracks:   # setting A: only GT-matched instances, track = GT R-M track id
        m = N.match_gt(ins, N.gt_rm(split), keep_all=False)
        m["tid"] = m.rm_id.astype(np.int64); m["matched"] = True
        m["count"] = m.gt_n.fillna(-1).astype(int)
        return m
    m = N.match_gt(rows, N.gt_rm(split), keep_all=True)
    m["count"] = np.where(m.matched.astype(bool), m.gt_n.fillna(-1), -1).astype(int)
    return m


def records_only(job):
    v, g, S, out_dir = job
    W, H = int(N.VS.W[v]), int(N.VS.H[v]); recs = []
    for r in g.sort_values("frame").itertuples(index=False):
        rb = [list(map(float, s.split(","))) for s in r.riders.split(";")] if isinstance(r.riders, str) and r.riders else []
        recs.append({"frame": int(r.frame), "track": int(r.tid), "union": (r.x1, r.y1, r.x2, r.y2), "riders": rb,
                     "count": int(r.count), "score": float(r.score), "n_assoc": int(r.n_assoc)})
    with open(os.path.join(out_dir, "crops", f"{v}.pkl"), "wb") as f:
        pickle.dump({"video": v, "split": "x", "W": W, "H": H, "records": recs, "jpgs": [b""] * len(recs)}, f)
    return v, len(recs)


def crop_video(job):
    import cv2
    v, g, S, out_dir = job
    cap = cv2.VideoCapture(VM[v]); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    per = {f: d for f, d in g.groupby("frame")}
    need = sorted(per); recs, jpgs = [], []
    fi, last = 0, (need[-1] if need else -1)
    while fi <= last:
        if fi in per:
            ok, img = cap.read()
            if not ok:
                break
            for r in per[fi].itertuples(index=False):
                U = (r.x1, r.y1, r.x2, r.y2); cb = expand_box(U, W, H)
                crop = img[cb[1]:cb[3], cb[0]:cb[2]]
                if crop.size == 0:
                    continue
                crop = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
                cw, ch = cb[2] - cb[0], cb[3] - cb[1]
                rb = []
                if isinstance(r.riders, str) and r.riders:
                    for s in r.riders.split(";"):
                        x1, y1, x2, y2 = map(float, s.split(","))
                        rb.append([min(max((x1 - cb[0]) / cw, 0), 1), min(max((y1 - cb[1]) / ch, 0), 1),
                                   min(max((x2 - cb[0]) / cw, 0), 1), min(max((y2 - cb[1]) / ch, 0), 1)])
                recs.append({"frame": fi, "track": int(r.tid), "union": tuple(map(float, U)), "crop_box": cb, "riders": rb,
                             "count": int(r.count), "score": float(r.score), "n_assoc": int(r.n_assoc)})
                jpgs.append(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        elif not cap.grab():
            break
        fi += 1
    out = os.path.join(out_dir, "crops", f"{v}.pkl")
    with open(out + ".tmp", "wb") as f:   # atomic: a crash never leaves a half-written pkl
        pickle.dump({"video": v, "split": "x", "W": W, "H": H, "records": recs, "jpgs": jpgs}, f)
    os.replace(out + ".tmp", out)
    return v, len(recs)


if __name__ == "__main__":
    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
    m = tracks_for(a.split)
    m.to_csv(os.path.join(a.out, f"tracks_{a.split}.csv.gz"), index=False)
    lab = m.groupby(["video", "tid"])["count"].max()
    print(f"[{a.split}] instances={len(m)} matched={m.matched.astype(bool).mean():.3f} tracks={len(lab)} "
          f"triple_tracks={(lab >= 3).sum()}", flush=True)
    if a.tracks_only:
        sys.exit(0)
    jobs = [(v, g, a.size, a.out) for v, g in m.groupby("video")]
    with Pool(a.workers) as p:
        for i, (v, n) in enumerate(p.imap_unordered(records_only if a.records_only else crop_video, jobs)):
            if i % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} {v} {n}", flush=True)
    sp = os.path.join(a.out, "splits.json")
    S = json.load(open(sp)) if os.path.exists(sp) else {"train": [], "val": [], "test": []}
    S[a.split] = sorted(N.SPL[a.split])
    for v in S[a.split]:   # every video needs a pkl, even with no instances
        p = os.path.join(a.out, "crops", f"{v}.pkl")
        if not os.path.exists(p):
            pickle.dump({"video": v, "split": "x", "W": int(N.VS.W[v]), "H": int(N.VS.H[v]), "records": [], "jpgs": []}, open(p, "wb"))
    json.dump(S, open(sp, "w"), indent=1)
    print("done", a.split)
