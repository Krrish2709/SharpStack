#!/usr/bin/env python3
"""make_frame_lists.py -- shared inputs for the reduced-budget light tier.
- outputs/frames/train_sub.txt : every 4th labelled train frame (frame % 20 == 0), absolute frame image paths
- outputs/frames/frames_sub.yaml  : 2-class data yaml (train_sub / val_sub)
- outputs/meta/video_size.csv  : native video W,H from the CVAT XML (to map predictions back to native pixels)
"""
import glob, os, sys
import pandas as pd
sys.path.insert(0, "tracking")
from parse_annotations import parse_xml, video_key
import xml.etree.ElementTree as ET

d = os.path.abspath("outputs/frames")
ims = sorted(os.listdir(d + "/images/train"))
sub = [x for x in ims if int(x.rsplit("_", 1)[1].split(".")[0]) % 20 == 0]
open(d + "/train_sub.txt", "w").write("".join(f"{d}/images/train/{x}\n" for x in sub))
open(d + "/frames_sub.yaml", "w").write(f"path: {d}\ntrain: train_sub.txt\nval: val_sub.txt\nnames:\n  0: helmet\n  1: no_helmet\n")
print(len(ims), "train images ->", len(sub), "in train_sub.txt")

os.makedirs("outputs/meta", exist_ok=True)
rows = []
for p in sorted(glob.glob("data/RideSafe-400/annotations/videoset*/**/*.xml", recursive=True)):
    s = None
    for ev, el in ET.iterparse(p):
        if el.tag == "original_size":
            s = (int(el.findtext("width")), int(el.findtext("height"))); break
    rows.append((video_key(p), *s))
pd.DataFrame(rows, columns=["video", "W", "H"]).to_csv("outputs/meta/video_size.csv", index=False)
print(len(rows), "videos", pd.DataFrame(rows, columns=["v", "W", "H"]).groupby(["W", "H"]).size().to_dict())
