"""Step 1: find videos/annotations, make splits, write GT files for the official eval,
and cut R-M instance crops (every 5th frame) into one pickle per video.

train/val crops come from ground-truth annotations; test crops come from DashCop's own
SAC + CA-SORT tracks (rm_preds), so the test-time inputs are exactly the instances the
DashCop triple-riding classifier sees.
"""
import argparse, glob, json, os, pickle, random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cvat import parse_cvat, gt_instances
from common import read_rm_preds, expand_box, video_stem, STRIDE, MAX_FRAME

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV")


def discover(videos_root, ann_root):
    vids = {}
    for ext in VIDEO_EXT:
        for p in glob.glob(os.path.join(videos_root, "**", "*" + ext), recursive=True):
            vids.setdefault(video_stem(p), p)
    xmls = glob.glob(os.path.join(ann_root, "**", "*.xml"), recursive=True)
    by_stem = {video_stem(x): x for x in xmls}
    by_dir = defaultdict(list)
    for x in xmls:
        by_dir[os.path.basename(os.path.dirname(x))].append(x)
    ann = {}
    for stem, vp in vids.items():
        if stem in by_stem:
            ann[stem] = by_stem[stem]
        elif len(by_dir.get(stem, [])) == 1:
            ann[stem] = by_dir[stem][0]
        else:
            same_dir = [x for x in xmls if os.path.dirname(x) == os.path.dirname(vp)]
            if len(same_dir) == 1 and len([v for v in vids.values() if os.path.dirname(v) == os.path.dirname(vp)]) == 1:
                ann[stem] = same_dir[0]
    return vids, ann


def write_gt_file(frames, path):
    """GT in the format tr_eval.py reads: 'frame label xmin ymin xmax ymax id' (label = #riders)."""
    with open(path, "w") as f:
        for fr in sorted(frames):
            if fr % STRIDE or fr >= MAX_FRAME:
                continue
            for inst in gt_instances(frames[fr]):
                x1, y1, x2, y2 = inst["union"]
                f.write(f"{fr} {inst['count']} {x1} {y1} {x2} {y2} {inst['track']}\n")


def process_video(job):
    stem, vpath, split, xml, rm_path, out_dir, S, q = job
    out_path = os.path.join(out_dir, "crops", f"{stem}.pkl")
    if os.path.exists(out_path):
        return stem, "cached", 0
    if split == "test":
        per_frame = read_rm_preds(rm_path)
    else:
        frames, _ = parse_cvat(xml)
        per_frame = {}
        for fr, fd in frames.items():
            if fr % STRIDE or fr >= MAX_FRAME:
                continue
            insts = [i for i in gt_instances(fd) if i["count"] >= 1]
            if insts:
                per_frame[fr] = insts
    per_frame = {k: v for k, v in per_frame.items() if k % STRIDE == 0 and k < MAX_FRAME}
    cap = cv2.VideoCapture(vpath)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    need = sorted(per_frame)
    records, jpgs = [], []
    fi, last = 0, (need[-1] if need else -1)
    needset = set(need)
    while fi <= last:
        if fi in needset:
            ok, img = cap.read()
            if not ok:
                break
            for inst in per_frame[fi]:
                cb = expand_box(inst["union"], W, H)
                crop = img[cb[1]:cb[3], cb[0]:cb[2]]
                if crop.size == 0:
                    continue
                crop = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
                ok2, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, q])
                cw, ch = cb[2] - cb[0], cb[3] - cb[1]
                rb = [[min(max((r[0] - cb[0]) / cw, 0), 1), min(max((r[1] - cb[1]) / ch, 0), 1),
                       min(max((r[2] - cb[0]) / cw, 0), 1), min(max((r[3] - cb[1]) / ch, 0), 1)]
                      for r in inst["riders"]]
                records.append({"frame": fi, "track": inst["track"], "union": tuple(map(float, inst["union"])),
                                "crop_box": cb, "riders": rb, "count": inst["count"]})
                jpgs.append(buf.tobytes())
        else:
            if not cap.grab():
                break
        fi += 1
    cap.release()
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"video": stem, "split": split, "W": W, "H": H, "records": records, "jpgs": jpgs}, f)
    os.replace(tmp, out_path)
    return stem, "ok", len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_root", required=True)
    ap.add_argument("--ann_root", required=True, help="folder searched recursively for CVAT .xml files")
    ap.add_argument("--rm_preds_dir", required=True, help="DashCop precomputed rm_preds (*_data.txt); defines the test set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop_size", type=int, default=192)
    ap.add_argument("--jpeg_q", type=int, default=90)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inspect_only", action="store_true")
    ap.add_argument("--splits_json", default="", help="use this train/val/test video split instead of a random one")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)

    vids, ann = discover(a.videos_root, a.ann_root)
    rm = {os.path.basename(p)[:-len("_data.txt")]: p for p in glob.glob(os.path.join(a.rm_preds_dir, "*_data.txt"))}
    print(f"[discover] videos={len(vids)} annotated={len(ann)} rm_preds={len(rm)}")
    test = sorted(s for s in rm if s in vids and s in ann)
    miss = sorted(s for s in rm if s not in vids or s not in ann)
    if miss:
        print(f"[warn] {len(miss)} rm_preds videos lack a video or annotation, e.g. {miss[:5]}")
    if not test:
        sys.exit("[error] no test videos found: check --rm_preds_dir / --videos_root / --ann_root")
    if a.splits_json:
        given = json.load(open(a.splits_json))
        splits = {k: sorted(s for s in given[k] if s in ann) for k in ("train", "val")}
        splits["test"] = test
    else:
        rest = sorted(s for s in ann if s not in rm)
        random.Random(a.seed).shuffle(rest)
        n_val = max(1, int(round(a.val_frac * len(rest))))
        splits = {"train": sorted(rest[n_val:]), "val": sorted(rest[:n_val]), "test": test}
    print("[splits] " + " ".join(f"{k}={len(v)}" for k, v in splits.items()))

    # annotation sanity check on a few files: labels and attributes actually present
    st = Counter()
    for s in (splits["train"][:5] + test[:2]):
        parse_cvat(ann[s], stats=st)
    print("[annotation check]", dict(st))
    if st.get("label:rider", 0) == 0 or not any(k.startswith("label:motor") or k == "label:bike" for k in st):
        print("[warn] rider/motorcycle labels not found with default names; see labels above and edit src/cvat.py")

    with open(os.path.join(a.out, "splits.json"), "w") as f:
        json.dump(splits, f, indent=1)
    with open(os.path.join(a.out, "video_map.json"), "w") as f:
        json.dump({s: vids[s] for s in vids}, f, indent=1)
    if a.inspect_only:
        return

    # GT for the official eval (test) and for reference (all)
    for sub in ("test", "all"):
        os.makedirs(os.path.join(a.out, "gt_instances", sub), exist_ok=True)
    for s in sorted(ann):
        frames, _ = parse_cvat(ann[s])
        write_gt_file(frames, os.path.join(a.out, "gt_instances", "all", f"{s}.txt"))
        if s in splits["test"]:
            write_gt_file(frames, os.path.join(a.out, "gt_instances", "test", f"{s}.txt"))

    jobs = [(s, vids[s], sp, ann.get(s), rm.get(s), a.out, a.crop_size, a.jpeg_q)
            for sp, lst in splits.items() for s in lst]
    n = 0
    with Pool(a.workers) as pool:
        for stem, status, k in pool.imap_unordered(process_video, jobs):
            n += 1
            print(f"[{n}/{len(jobs)}] {stem}: {status} {k} crops", flush=True)

    # summary
    for sp, lst in splits.items():
        tracks, tr = 0, 0
        for s in lst:
            with open(os.path.join(a.out, "crops", f"{s}.pkl"), "rb") as f:
                d = pickle.load(f)
            per = defaultdict(int)
            for r in d["records"]:
                per[r["track"]] = max(per[r["track"]], r["count"])
            tracks += len(per); tr += sum(v >= 3 for v in per.values())
        extra = f", triple-riding tracks={tr}" if sp != "test" else ""
        print(f"[summary] {sp}: videos={len(lst)} tracks={tracks}{extra}")


if __name__ == "__main__":
    main()
