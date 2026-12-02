#!/usr/bin/env python3
"""extract_frames.py -- YOLO dataset for DashCop part 1 (helmet / no-helmet detector).

Uses OUR frozen split (outputs/annotations/splits.json) and only the labelled frames
(frame % 5 == 0). For every such frame of every video it saves a JPEG (resized so the long
side is --max-side px; YOLO labels are normalised, so resizing does not change them) and a
YOLO label file with classes 0 = helmet, 1 = no_helmet. Frames with no helmet boxes are kept
as background images. Boxes marked 'outside' are dropped; occluded boxes are kept.

Output: <out>/images/{train,val,test}/<video>_<frame>.jpg, <out>/labels/..., <out>/frames.yaml,
        <out>/summary.json
Run from $RIDESAFE_ROOT:
  python data_prep/extract_frames.py --root data/RideSafe-400 --prep outputs/annotations \
         --out outputs/frames --workers 16
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_annotations import parse_xml, video_key

CLS = {"helmet": 0, "no_helmet": 1}


def work(job):
    video, split, xml, mp4, out, max_side = job
    frames, _, _ = parse_xml(xml)
    cap = cv2.VideoCapture(mp4)
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    scale = min(1.0, max_side / max(W, H))
    di, dl = os.path.join(out, "images", split), os.path.join(out, "labels", split)
    n_img = n_box = 0
    counts = {"helmet": 0, "no_helmet": 0}
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % 5 == 0:
            name = f"{video}_{f:05d}"
            lines = []
            for lab, (x1, y1, x2, y2) in frames.get(f, {}).get("helmet", []):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"{CLS[lab]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                counts[lab] += 1
            if scale < 1.0:
                img = cv2.resize(img, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(di, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(dl, name + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
        f += 1
    cap.release()
    return split, video, n_img, n_box, counts, f"{int(W)}x{int(H)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=1920)
    args = ap.parse_args()
    splits = json.load(open(os.path.join(args.prep, "splits.json")))
    xmls = {video_key(p): p for p in glob.glob(os.path.join(args.root, "annotations", "**", "*.xml"), recursive=True)}
    mp4s = {os.path.basename(p).split(".")[0]: p for p in glob.glob(os.path.join(args.root, "videos", "**", "*.mp4"), recursive=True)}
    jobs = []
    for split, vids in splits.items():
        for d in ("images", "labels"):
            os.makedirs(os.path.join(args.out, d, split), exist_ok=True)
        for v in vids:
            if v in xmls and v in mp4s:
                jobs.append((v, split, xmls[v], mp4s[v], args.out, args.max_side))
            else:
                print("MISSING", v, v in xmls, v in mp4s)
    print(f"{len(jobs)} videos")
    summ = {}
    with Pool(args.workers) as pool:
        for i, (split, v, ni, nb, c, res) in enumerate(pool.imap_unordered(work, jobs), 1):
            s = summ.setdefault(split, {"videos": 0, "images": 0, "boxes": 0, "helmet": 0, "no_helmet": 0})
            s["videos"] += 1; s["images"] += ni; s["boxes"] += nb
            s["helmet"] += c["helmet"]; s["no_helmet"] += c["no_helmet"]
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} videos done", flush=True)
    out = os.path.abspath(args.out)
    with open(os.path.join(out, "frames.yaml"), "w") as fh:
        fh.write(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: helmet\n  1: no_helmet\n")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("dataset yaml:", os.path.join(out, "frames.yaml"))


if __name__ == "__main__":
    main()
