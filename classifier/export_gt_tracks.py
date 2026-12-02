"""Export the ground-truth rider-motorcycle tracks from the CVAT annotations. Used by classifier/prepare.py to
build work/prepared (video map and ground-truth instances). Writes <video>_data.txt in DashCop's rm_preds format:
first line = frame size, then 'frame label x1 y1 x2 y2 track_id assoc_id' with label 0 = rider,
1 = motorcycle; a rider belongs to the motorcycle whose assoc_id equals its own (read_rm_preds rule).
Usage: python export_gt_tracks.py --ann_root DIR --splits_json splits.json --out DIR"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from cvat import parse_cvat
from common import video_stem

ap = argparse.ArgumentParser()
ap.add_argument("--ann_root", required=True); ap.add_argument("--splits_json", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--size", default="1920 1080")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
test = json.load(open(a.splits_json))["test"]
xmls = {video_stem(x): x for x in glob.glob(os.path.join(a.ann_root, "**", "*.xml"), recursive=True)}
n_r = n_m = 0
for v in test:
    frames, _ = parse_cvat(xmls[v])
    with open(os.path.join(a.out, f"{v}_data.txt"), "w") as f:
        f.write(a.size + "\n")
        for fr in sorted(frames):
            for x1, y1, x2, y2, aid in frames[fr]["riders"]:
                f.write(f"{fr} 0 {x1} {y1} {x2} {y2} -1 {aid}\n"); n_r += 1
            for x1, y1, x2, y2, mid in frames[fr]["motors"]:
                f.write(f"{fr} 1 {x1} {y1} {x2} {y2} {mid} {mid}\n"); n_m += 1
print(f"wrote {len(test)} GT rm_preds files to {a.out}: {n_r} rider boxes, {n_m} motorcycle boxes")
