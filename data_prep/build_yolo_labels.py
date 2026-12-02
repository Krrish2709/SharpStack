#!/usr/bin/env python3
"""build_yolo_labels.py -- shared 4-class full-frame labels (0 helmet, 1 no_helmet, 2 rider, 3 motorcycle) from the XML,
labelled frames only, same frames/images as outputs/frames (images are symlinked, never copied or changed).

outputs/yolo_labels/images/{split} -> symlink to outputs/frames/images/{split}
outputs/yolo_labels/labels/{split}/<video>_<frame>.txt   YOLO txt (normalised by native W,H = same as by 1920 image)
outputs/yolo_labels/{train_sub,val_sub}.txt              the shared subsets, re-pointed at outputs/yolo_labels/images
outputs/yolo_labels/yolo_labels.yaml                             data yaml (train_sub / val_sub)
outputs/yolo_labels/coco_{train_sub,val_sub}.json        COCO json in 1920-image pixels (file_name relative to images/)
"""
import glob, json, os, sys
import pandas as pd
sys.path.insert(0, "tracking")
from parse_annotations import parse_xml, video_key

OUT = os.path.abspath("outputs/yolo_labels"); HNH = os.path.abspath("outputs/frames")
NAMES = ["helmet", "no_helmet", "rider", "motorcycle"]
splits = json.load(open("outputs/annotations/splits.json"))
split_of = {v: s for s, vs in splits.items() for v in vs}
vs = pd.read_csv("outputs/meta/video_size.csv").set_index("video")
for s in ("train", "val", "test"):
    os.makedirs(f"{OUT}/labels/{s}", exist_ok=True)
    if not os.path.islink(f"{OUT}/images/{s}"):
        os.makedirs(f"{OUT}/images", exist_ok=True); os.symlink(f"{HNH}/images/{s}", f"{OUT}/images/{s}")

boxes = {}       # stem -> list of (cls, x1, y1, x2, y2) native px
n = 0
for p in sorted(glob.glob("data/RideSafe-400/annotations/videoset*/**/*.xml", recursive=True)):
    v = video_key(p); s = split_of[v]; W, H = vs.at[v, "W"], vs.at[v, "H"]
    frames, _, _ = parse_xml(p)
    for f, fr in frames.items():
        if f % 5:
            continue
        b = [(NAMES.index(lab), *bx) for lab, bx in fr["helmet"]]
        b += [(2, *bx) for _, _, bx, _ in fr["rider"]]
        b += [(3, *bx) for bx, _ in fr["motor"].values()]
        boxes[f"{v}_{f:05d}"] = (s, W, H, b)
    n += 1
    if n % 50 == 0:
        print(n, "videos", flush=True)

stats = {s: [0, 0, [0] * 4] for s in ("train", "val", "test")}
for s in ("train", "val", "test"):
    for im in os.listdir(f"{HNH}/images/{s}"):           # one label file per existing image (empty if none)
        stem = im[:-4]
        _, W, H, b = boxes.get(stem, (s, 1, 1, []))
        lines = []
        for c, x1, y1, x2, y2 in b:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            stats[s][2][c] += 1
        open(f"{OUT}/labels/{s}/{stem}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
        stats[s][0] += 1; stats[s][1] += len(lines)
print({s: dict(images=v[0], boxes=v[1], **dict(zip(NAMES, v[2]))) for s, v in stats.items()})

for k in ("train_sub", "val_sub"):
    ps = [l.strip().replace(HNH + "/images/", OUT + "/images/") for l in open(f"{HNH}/{k}.txt")]
    open(f"{OUT}/{k}.txt", "w").write("".join(p + "\n" for p in ps))
    # COCO json (pixels of the 1920x1080 images)
    imgs, anns = [], []
    for i, p in enumerate(ps):
        stem = os.path.basename(p)[:-4]; s = p.split("/images/")[1].split("/")[0]
        _, W, H, b = boxes.get(stem, (s, 1920, 1080, []))
        r = 1920 / W
        imgs.append(dict(id=i, file_name=f"{s}/{stem}.jpg", width=1920, height=1080))
        for c, x1, y1, x2, y2 in b:
            x1, y1, x2, y2 = max(0, x1) * r, max(0, y1) * r, min(W, x2) * r, min(H, y2) * r
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            anns.append(dict(id=len(anns), image_id=i, category_id=c + 1, bbox=[x1, y1, x2 - x1, y2 - y1],
                             area=(x2 - x1) * (y2 - y1), iscrowd=0))
    json.dump(dict(images=imgs, annotations=anns, categories=[dict(id=i + 1, name=n) for i, n in enumerate(NAMES)]),
              open(f"{OUT}/coco_{k}.json", "w"))
    print(k, len(ps), "images", len(anns), "boxes")
open(f"{OUT}/yolo_labels.yaml", "w").write(f"path: {OUT}\ntrain: train_sub.txt\nval: val_sub.txt\nnames:\n" +
                                   "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
