"""Step 3: run a trained model on the test tracks (DashCop's own SAC + CA-SORT tracks)
and write predictions in the exact format DashCop's tr_eval.py reads:
    frame label xmin ymin xmax ymax track_id lp
label = 3 for every frame of a track flagged as triple riding, else 1/2 (#detected riders).
The boxes/track ids are the same R-M instances DashCop's classifier is scored on."""
import argparse, json, os, sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data import load_split, TrackClips
from model import TrackGNN
from train import predict_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="folder for <video>.txt prediction files")
    ap.add_argument("--clips", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=None, help="default: the val-selected threshold")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ta = ck["args"]
    model = TrackGNN(ta["backbone"], False, d=ta["dim"], layers=ta["layers"], no_gnn=ta["no_gnn"])
    model.load_state_dict(ck["model"]); model.to(dev)
    thr = a.threshold if a.threshold is not None else ck["threshold"]

    splits = json.load(open(os.path.join(a.data, "splits.json")))
    tracks, jpgs, recs = load_split(a.data, splits["test"])
    ds = TrackClips(tracks, jpgs, recs, T=ta["T"], size=ta["size"], train=False, rider_drop=0.0, clips_per_track=a.clips)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    probs, p3max, p3mean = predict_tracks(model, dl, len(tracks), dev, dev.type == "cuda", return_counts=True)

    os.makedirs(a.out, exist_ok=True)
    lines = {v: [] for v in splits["test"]}
    out_probs = {}
    for t, p in zip(tracks, probs):
        tr = bool(p > thr)
        out_probs[f"{t['video']}|{t['track']}"] = float(p)
        for j in t["idx"]:
            r = recs[j]
            lab = 3 if tr else min(max(len(r["riders"]), 1), 2)
            x1, y1, x2, y2 = r["union"]
            lines[t["video"]].append((r["frame"], f"{r['frame']} {lab} {x1} {y1} {x2} {y2} {t['track']} NA"))
    for v, ls in lines.items():  # one file per test video, even if empty (the eval skips missing files)
        with open(os.path.join(a.out, f"{v}.txt"), "w") as f:
            for _, l in sorted(ls):
                f.write(l + "\n")
    keys = [f"{t['video']}|{t['track']}" for t in tracks]
    json.dump({"threshold": thr, "track_probs": out_probs, "track_p3max": dict(zip(keys, map(float, p3max))),
               "track_p3mean": dict(zip(keys, map(float, p3mean)))}, open(os.path.join(a.out, "_probs.json"), "w"))
    print(f"wrote {len(lines)} files to {a.out}; flagged {int((probs > thr).sum())}/{len(tracks)} tracks (thr={thr:.3f})")


if __name__ == "__main__":
    main()
