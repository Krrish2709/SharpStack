#!/usr/bin/env python3
"""parse_annotations.py -- RideSafe-400 preprocessing for helmet-violation + triple-riding.

Parses the CVAT-for-video 1.1 XML of every video and builds the unit both tasks are scored on:
the rider-motorcycle (R-M) instance track. Rule from the dataset card / DashCop: a rider
belongs to a motorcycle when rider.association_id == motorcycle.motor_track_id.

Per R-M instance and frame we store: union box (motorcycle + its riders), number of visible
riders, and the helmet / no_helmet boxes assigned to each rider (assignment = helmet box whose
centre lies inside the rider's upper half with the largest overlap; DashCop does not ship an
explicit helmet->rider link, so this is our reconstruction and is reported as such).

Track-level labels (what DashCop's Tables 3-4 score):
  triple      = 1 if >=3 riders are visible in at least --min-triple-frames frames
  rider_count = mode of per-frame count over frames where the instance is unoccluded
  no_helmet   = 1 if any rider track's majority label is no_helmet

Splits (configurable): test = videoset1 (100 videos; matches DashCop eval code, which reads
Video_set_1), val = --val-videos videos drawn from videosets 2-4 with a fixed seed, train = rest.
The paper reports 200/100/100; the HF card says 300/50/50 -> we default to the paper.

Outputs in --out:
  rm_frames.csv.gz   one row per (video, rm_id, frame): box, n_riders, helmet/no_helmet counts
  rm_tracks.json      one record per R-M track: split, video, length, labels
  splits.json         video lists per split
  ridesafe_stats.json counts used in the check-in slides
Usage:
  python parse_annotations.py --root $PROJ/data/RideSafe-400 --out $PROJ/outputs/annotations
"""
import argparse, glob, json, os, random, re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import pandas as pd

VIDEO_RE = re.compile(r"(\d{14}_\d{4})")


def video_key(path):
    m = VIDEO_RE.search(path)
    return m.group(1) if m else os.path.splitext(os.path.basename(os.path.dirname(path)))[0]


def attr(el, name):
    for a in el.findall("attribute"):
        if a.get("name") == name:
            try:
                return int(float(a.text))
            except (TypeError, ValueError):
                return None
    return None


def parse_xml(path):
    """Return {frame: {'motor': {mid: (box, occl)}, 'rider': [(rid, aid, box, occl)], 'helmet': [(lbl, box)]}}, meta"""
    root = ET.parse(path).getroot()
    meta = {}
    size = root.find("./meta/task/original_size")
    if size is not None:
        meta = {"width": int(size.findtext("width", "0")), "height": int(size.findtext("height", "0"))}
    meta["frames"] = int(root.findtext("./meta/task/size", "0") or 0)
    frames = defaultdict(lambda: {"motor": {}, "rider": [], "helmet": []})
    labels = Counter()
    for tr in root.findall("track"):
        lab = tr.get("label"); tid = int(tr.get("id"))
        for b in tr.findall("box"):
            if b.get("outside") == "1":
                continue
            f = int(b.get("frame"))
            box = tuple(float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            occ = b.get("occluded") == "1"
            labels[lab] += 1
            if lab == "motorcycle":
                mid = attr(b, "motor_track_id")
                frames[f]["motor"][mid if mid not in (None, -1) else -tid - 1] = (box, occ)
            elif lab == "rider":
                frames[f]["rider"].append((tid, attr(b, "association_id"), box, occ))
            elif lab in ("helmet", "no_helmet"):
                frames[f]["helmet"].append((lab, box))
    return frames, meta, labels


def union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def assign_helmets(riders, helmets):
    """helmet box -> rider (rid). Centre must fall in rider's upper 60%; pick max intersection/helmet area."""
    out = defaultdict(list)
    for lab, h in helmets:
        cx, cy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        ha = max(1e-6, (h[2] - h[0]) * (h[3] - h[1]))
        best, best_ov = None, 0.3
        for rid, _, r, _ in riders:
            if not (r[0] <= cx <= r[2] and r[1] <= cy <= r[1] + 0.6 * (r[3] - r[1])):
                continue
            iw = max(0, min(h[2], r[2]) - max(h[0], r[0])); ih = max(0, min(h[3], r[3]) - max(h[1], r[1]))
            ov = iw * ih / ha
            if ov > best_ov:
                best, best_ov = rid, ov
        if best is not None:
            out[best].append(lab)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-videos", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-triple-frames", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    xmls = sorted(glob.glob(os.path.join(args.root, "annotations", "videoset*", "**", "*.xml"), recursive=True))
    print(f"{len(xmls)} XML files")
    vset = {}
    for p in xmls:
        m = re.search(r"videoset(\d)", p); vset[video_key(p)] = int(m.group(1)) if m else 0

    vids_by_set = defaultdict(list)
    for v, s in vset.items():
        vids_by_set[s].append(v)
    pool = sorted(v for s in (2, 3, 4) for v in vids_by_set[s])
    random.Random(args.seed).shuffle(pool)
    splits = {"test": sorted(vids_by_set[1]), "val": sorted(pool[:args.val_videos]), "train": sorted(pool[args.val_videos:])}
    split_of = {v: k for k, vs in splits.items() for v in vs}
    json.dump(splits, open(os.path.join(args.out, "splits.json"), "w"), indent=1)

    rows, tracks, label_tot, metas = [], [], Counter(), {}
    for p in xmls:
        v = video_key(p)
        frames, meta, labels = parse_xml(p)
        metas[v] = meta; label_tot.update(labels)
        per_track = defaultdict(list)   # mid -> [(frame, n_riders, helmet_by_rider, occl_any)]
        rider_helmet = defaultdict(lambda: defaultdict(Counter))  # mid -> rid -> Counter
        for f, fr in frames.items():
            helm = assign_helmets(fr["rider"], fr["helmet"])
            for mid, (mbox, mocc) in fr["motor"].items():
                rs = [r for r in fr["rider"] if r[1] is not None and r[1] == mid]
                box = union([mbox] + [r[2] for r in rs])
                nh = sum(helm[r[0]].count("helmet") for r in rs)
                nnh = sum(helm[r[0]].count("no_helmet") for r in rs)
                occ = mocc or any(r[3] for r in rs)
                for r in rs:
                    rider_helmet[mid][r[0]].update(helm[r[0]])
                rows.append((v, mid, f, *[round(x, 1) for x in box], len(rs), nh, nnh, occ))
                per_track[mid].append((f, len(rs), occ))
        for mid, obs in per_track.items():
            counts = [n for _, n, o in obs if not o] or [n for _, n, _ in obs]
            n_triple = sum(1 for _, n, _ in obs if n >= 3)
            rider_maj = {rid: c.most_common(1)[0][0] for rid, c in rider_helmet[mid].items() if c}
            tracks.append({
                "video": v, "videoset": vset.get(v, 0), "split": split_of.get(v, "unassigned"), "rm_id": mid,
                "length": len(obs), "first_frame": min(f for f, _, _ in obs), "last_frame": max(f for f, _, _ in obs),
                "rider_count_mode": Counter(counts).most_common(1)[0][0], "rider_count_max": max(counts),
                "triple": int(n_triple >= args.min_triple_frames), "triple_frames": n_triple,
                "riders_with_helmet_label": len(rider_maj),
                "no_helmet": int(any(l == "no_helmet" for l in rider_maj.values())),
                "has_helmet_label": int(bool(rider_maj)),
            })
        print(f"{v}: set{vset.get(v)} {split_of.get(v)} frames={meta.get('frames')} rm_tracks={len(per_track)}", flush=True)

    df = pd.DataFrame(rows, columns=["video", "rm_id", "frame", "x1", "y1", "x2", "y2", "n_riders", "n_helmet", "n_no_helmet", "occluded"])
    df.to_csv(os.path.join(args.out, "rm_frames.csv.gz"), index=False)
    json.dump(tracks, open(os.path.join(args.out, "rm_tracks.json"), "w"))

    T = pd.DataFrame(tracks)
    stats = {"xml_files": len(xmls), "videos_per_set": {f"videoset{k}": len(v) for k, v in sorted(vids_by_set.items())},
             "split_videos": {k: len(v) for k, v in splits.items()},
             "raw_box_counts": dict(label_tot),
             "resolutions": dict(Counter(f"{m.get('width')}x{m.get('height')}" for m in metas.values())),
             "frames_per_video_median": int(pd.Series([m.get("frames", 0) for m in metas.values()]).median()) if metas else 0,
             "rm_frame_rows": len(df)}
    if len(T):
        by = T.groupby("split")
        stats["per_split"] = {s: {
            "rm_tracks": int(len(g)),
            "rider_count_mode": {int(k): int(c) for k, c in g["rider_count_mode"].value_counts().sort_index().items()},
            "triple_tracks": int(g["triple"].sum()),
            "tracks_with_helmet_label": int(g["has_helmet_label"].sum()),
            "no_helmet_tracks": int(g["no_helmet"].sum()),
            "track_len_median": int(g["length"].median())} for s, g in by}
    json.dump(stats, open(os.path.join(args.out, "ridesafe_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
