"""Parse RideSafe-400 CVAT XML (CVAT for video 1.1, also tolerates CVAT for images 1.1).

Returns, per frame, the rider and motorcycle boxes with their association ids:
    {frame: {"riders": [(x1,y1,x2,y2,assoc_id)], "motors": [(x1,y1,x2,y2,motor_id)]}}
A rider belongs to a motorcycle when rider.assoc_id == motor.motor_id.
"""
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter


def _attr(box, names):
    for a in box.findall("attribute"):
        if a.get("name") in names:
            try:
                return int(float(a.text))
            except (TypeError, ValueError):
                return None
    return None


def parse_cvat(xml_path, rider_labels=("rider",), motor_labels=("motorcycle", "motorbike", "bike"),
               rider_attr=("association_id",), motor_attr=("motor_track_id", "association_id"),
               stats=None):
    root = ET.parse(xml_path).getroot()
    frames = defaultdict(lambda: {"riders": [], "motors": []})
    st = stats if stats is not None else Counter()

    def add(label, frame, box, track_id):
        if box.get("outside", "0") == "1":
            return
        x1, y1 = float(box.get("xtl")), float(box.get("ytl"))
        x2, y2 = float(box.get("xbr")), float(box.get("ybr"))
        st[f"label:{label}"] += 1
        if label in rider_labels:
            aid = _attr(box, rider_attr)
            if aid is None:
                st["rider_without_assoc_id"] += 1
                aid = -1
            frames[frame]["riders"].append((x1, y1, x2, y2, aid))
        elif label in motor_labels:
            mid = _attr(box, motor_attr)
            if mid is None:
                st["motor_without_motor_track_id"] += 1
                mid = 1_000_000 + (track_id if track_id is not None else 0)
            frames[frame]["motors"].append((x1, y1, x2, y2, mid))

    # CVAT for video: <track label=...><box frame=...>
    for tr in root.iter("track"):
        label = tr.get("label")
        tid = int(tr.get("id")) if tr.get("id") is not None else None
        for box in tr.findall("box"):
            add(label, int(box.get("frame")), box, tid)
    # CVAT for images: <image id=...><box label=...>
    for img in root.iter("image"):
        f = int(img.get("id"))
        for box in img.findall("box"):
            add(box.get("label"), f, box, None)
    return dict(frames), st


def gt_instances(frame_dict):
    """Rider-motorcycle instances for one frame.

    Returns list of dicts: motor_id, union box, motor box, rider boxes, count (#riders).
    Motorcycles with zero riders are kept with count 0 (the official eval ignores label 0).
    """
    out = []
    for (mx1, my1, mx2, my2, mid) in frame_dict["motors"]:
        riders = [r[:4] for r in frame_dict["riders"] if r[4] == mid and r[4] != -1]
        xs1 = [mx1] + [r[0] for r in riders]
        ys1 = [my1] + [r[1] for r in riders]
        xs2 = [mx2] + [r[2] for r in riders]
        ys2 = [my2] + [r[3] for r in riders]
        out.append({"track": int(mid), "union": (min(xs1), min(ys1), max(xs2), max(ys2)),
                    "motor": (mx1, my1, mx2, my2), "riders": riders, "count": len(riders)})
    return out
