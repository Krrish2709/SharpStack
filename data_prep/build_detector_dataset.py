#!/usr/bin/env python3
"""build_detector_dataset.py -- rider / motorcycle detector dataset.
Labels = outputs/yolo_labels (built from the XML, outside boxes dropped) keeping only rider (class 2 -> 0)
and motorcycle (class 3 -> 1). Images symlinked from outputs/frames (1920-px long side), same
train_sub / val_sub frame lists. Output: outputs/detector_data/{images,labels,train_sub.txt,
val_sub.txt,detector.yaml,summary.json}"""
import json, os
R = os.path.abspath("outputs/detector_data"); F4 = os.path.abspath("outputs/yolo_labels")
os.makedirs(f"{R}/images", exist_ok=True)
st = {}
for s in ("train", "val", "test"):
    if not os.path.islink(f"{R}/images/{s}"):
        os.symlink(os.path.abspath(f"outputs/frames/images/{s}"), f"{R}/images/{s}")
    os.makedirs(f"{R}/labels/{s}", exist_ok=True)
    n = b = 0
    for fn in os.listdir(f"{F4}/labels/{s}"):
        out = []
        for l in open(f"{F4}/labels/{s}/{fn}"):
            p = l.split()
            if p and p[0] in ("2", "3"):
                out.append(" ".join([str(int(p[0]) - 2)] + p[1:]))
        open(f"{R}/labels/{s}/{fn}", "w").write("\n".join(out) + ("\n" if out else ""))
        n += 1; b += len(out)
    st[s] = dict(label_files=n, boxes=b)
for lst in ("train_sub", "val_sub"):
    L = [l.strip().replace(F4, R) for l in open(f"{F4}/{lst}.txt") if l.strip()]
    open(f"{R}/{lst}.txt", "w").write("\n".join(L) + "\n"); st[lst] = len(L)
open(f"{R}/detector.yaml", "w").write(f"path: {R}\ntrain: train_sub.txt\nval: val_sub.txt\nnames:\n  0: rider\n  1: motorcycle\n")
json.dump(st, open(f"{R}/summary.json", "w"), indent=1); print(st)
