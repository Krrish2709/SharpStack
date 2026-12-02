"""Shared helpers: DashCop prediction parsing (identical rules to DashCop's clf_infer.py) and crop geometry."""
import os
from collections import defaultdict

STRIDE = 5        # DashCop writes / evaluates every 5th frame
MAX_FRAME = 2000  # tr_eval.py evaluates frames 0..1995


def _iou_pos(a, b):
    # same test as get_iou(...) > 0 in clf_infer.py (strictly positive intersection)
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1])) > 0


def read_rm_preds(path):
    """Read DashCop '<video>_data.txt' (SAC + CA-SORT output) and build R-M instances
    exactly as clf_infer.py does. Returns {frame: [instance dicts]}."""
    riders, motors = defaultdict(list), defaultdict(list)
    with open(path) as f:
        lines = f.readlines()[1:]  # first line is the frame size
    for line in lines:
        p = line.strip().split(" ")
        if len(p) < 8 or p[1] not in ("0", "1"):
            continue
        fr, lab = int(p[0]), int(p[1])
        box = (float(p[2]), float(p[3]), float(p[4]), float(p[5]))
        tid, aid = int(p[6]), int(p[7])
        (riders if lab == 0 else motors)[fr].append((box, tid, aid))
    out = {}
    for fr, mlist in motors.items():
        if fr not in riders:
            continue
        insts = []
        for mbox, mtid, maid in mlist:
            rs = [rb for rb, _, raid in riders[fr] if raid == maid and raid != -1 and _iou_pos(rb, mbox)]
            if not rs:
                continue
            union = (min([mbox[0]] + [r[0] for r in rs]), min([mbox[1]] + [r[1] for r in rs]),
                     max([mbox[2]] + [r[2] for r in rs]), max([mbox[3]] + [r[3] for r in rs]))
            insts.append({"track": mtid, "union": union, "motor": mbox, "riders": rs, "count": -1})
        if insts:
            out[fr] = insts
    return out


def expand_box(box, W, H, left=0.15, right=0.15, top=0.30, bottom=0.10):
    """Context crop around an R-M instance. Extra room on top so a rider the detector
    missed is still inside the crop. Same rule for train and test."""
    x1, y1, x2, y2 = box
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(x1 - left * w)); cy1 = max(0, int(y1 - top * h))
    cx2 = min(W, int(x2 + right * w) + 1); cy2 = min(H, int(y2 + bottom * h) + 1)
    if cx2 - cx1 < 2: cx2 = min(W, cx1 + 2)
    if cy2 - cy1 < 2: cy2 = min(H, cy1 + 2)
    return (cx1, cy1, cx2, cy2)


def video_stem(path):
    return os.path.splitext(os.path.basename(path))[0]
