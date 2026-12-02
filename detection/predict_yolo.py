#!/usr/bin/env python3
"""predict_yolo.py -- batched Ultralytics inference on full frames, boxes written in NATIVE video pixels.

Input: a txt list of frame image paths (<video>_<frame>.jpg), or --split val|test for all labelled frames.
Output csv: video, frame, cls, x1, y1, x2, y2, score  (cls = model class index,
mapped through --cls-map; we use '0:2,1:3' = rider, motorcycle).
Images are decoded and resized to --imgsz long side in DataLoader workers; the model letterboxes only.
"""
import argparse, os, sys, time
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tracking"))
from track_utils import safe_to_csv


class Frames(Dataset):
    def __init__(self, paths, imgsz):
        self.p, self.s = paths, imgsz

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = cv2.imread(self.p[i])
        h, w = im.shape[:2]
        r = self.s / max(h, w)
        if r != 1:
            im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        return im, self.p[i], w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", choices=["val", "test"])
    ap.add_argument("--list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cls-map", default="", help="model_cls:eval_cls,... (default identity)")
    ap.add_argument("--crop-meta", help="meta.csv of a crop dataset: boxes are shifted/scaled to native pixels and tagged with rm_id")
    a = ap.parse_args()
    if a.list:
        paths = [l.strip() for l in open(a.list) if l.strip()]
    else:
        d = os.path.abspath(f"outputs/frames/images/{a.split}")
        paths = [f"{d}/{x}" for x in sorted(os.listdir(d))]
    if a.limit:
        paths = paths[:a.limit]
    vs = pd.read_csv("outputs/meta/video_size.csv").set_index("video")
    meta = pd.read_csv(a.crop_meta).set_index("path") if a.crop_meta else None
    cmap = {int(k): int(v) for k, v in (kv.split(":") for kv in a.cls_map.split(",") if kv)}

    from ultralytics import YOLO
    model = YOLO(a.weights)
    dl = DataLoader(Frames(paths, a.imgsz), batch_size=a.batch, num_workers=a.workers, collate_fn=lambda b: b)
    rows, t0 = [], time.time()
    for i, b in enumerate(dl):
        ims, ps, ws = [x[0] for x in b], [x[1] for x in b], [x[2] for x in b]
        res = model.predict(ims, imgsz=a.imgsz, conf=a.conf, iou=a.iou, half=True, verbose=False)
        for im, p, w0, r in zip(ims, ps, ws, res):
            if meta is not None:                        # crop: resized -> crop px -> 1920 frame px -> native px
                m = meta.loc[p]
                video, frame, rm_id = m.video, int(m.frame), int(m.rm_id)
                k, ox, oy, s = w0 / im.shape[1], m.x0, m.y0, m.scale_to_native
            else:                                       # full frame: resized -> native px
                video, frame = os.path.basename(p)[:-4].rsplit("_", 1)
                frame, rm_id = int(frame), None
                k, ox, oy, s = vs.at[video, "W"] / im.shape[1], 0.0, 0.0, 1.0
            bx = r.boxes
            xy = bx.xyxy.cpu().numpy() * k
            xy = (xy + [ox, oy, ox, oy]) * s
            for c, sc, (x1, y1, x2, y2) in zip(bx.cls.cpu().numpy().astype(int), bx.conf.cpu().numpy(), xy):
                row = (video, frame, cmap.get(c, c), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(float(sc), 4))
                rows.append(row + ((rm_id,) if meta is not None else ()))
        if i % 100 == 0:
            print(f"{(i + 1) * a.batch}/{len(paths)} images, {len(rows)} boxes, {time.time() - t0:.0f}s", flush=True)
    cols = ["video", "frame", "cls", "x1", "y1", "x2", "y2", "score"] + (["rm_id"] if meta is not None else [])
    df = pd.DataFrame(rows, columns=cols)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    safe_to_csv(df, a.out)
    print(f"done {len(paths)} images, {len(df)} boxes in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
