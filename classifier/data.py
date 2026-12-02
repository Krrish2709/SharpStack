"""Track-clip dataset. One sample = one motorcycle track, summarised by T frames spread
over the whole track. Each frame gives a crop image and the rider boxes inside it."""
import os, pickle, random
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
R_MAX = 6  # max rider nodes per frame
GEO_DIM = 7


def load_split(data_dir, videos):
    """Returns (tracks, jpgs, recs, sizes). tracks: list of dicts with sorted record indices."""
    jpgs, recs, tracks = [], [], []
    for v in videos:
        p = os.path.join(data_dir, "crops", f"{v}.pkl")
        with open(p, "rb") as f:
            d = pickle.load(f)
        base = len(recs)
        by_track = defaultdict(list)
        for i, r in enumerate(d["records"]):
            r = dict(r); r["W"], r["H"] = d["W"], d["H"]
            recs.append(r); jpgs.append(d["jpgs"][i])
            by_track[r["track"]].append(base + i)
        for t, idx in by_track.items():
            idx.sort(key=lambda j: recs[j]["frame"])
            label = int(max(recs[j]["count"] for j in idx) >= 3)
            tracks.append({"video": v, "track": t, "idx": idx, "label": label})
    ma = float(os.environ.get("MIN_AREA", "0"))   # keep only tracks that reach the scorer's instance size
    if ma > 0:
        def big(t):
            return max((recs[j]["union"][2] - recs[j]["union"][0]) * (recs[j]["union"][3] - recs[j]["union"][1])
                       / (recs[j]["W"] * recs[j]["H"]) for j in t["idx"]) > ma
        tracks = [t for t in tracks if big(t)]
    return tracks, jpgs, recs


def pick_frames(n, T, rng=None, offset=None):
    """T indices spread over [0, n). Random inside each bin (train) or fixed offset in [0,1)."""
    if n <= T:
        return list(range(n))
    edges = np.linspace(0, n, T + 1)
    out = []
    for k in range(T):
        lo, hi = int(edges[k]), max(int(edges[k]) + 1, int(edges[k + 1]))
        u = rng.random() if rng is not None else (0.5 if offset is None else offset)
        out.append(min(n - 1, lo + int(u * (hi - lo))))
    return out


class TrackClips(Dataset):
    def __init__(self, tracks, jpgs, recs, T=8, size=192, train=False, rider_drop=0.3,
                 clips_per_track=1, seed=0):
        self.tracks, self.jpgs, self.recs = tracks, jpgs, recs
        self.T, self.size, self.train, self.rider_drop = T, size, train, rider_drop
        self.K = clips_per_track
        self.seed = seed

    def __len__(self):
        return len(self.tracks) * self.K

    def labels(self):
        return [t["label"] for t in self.tracks]

    def _img(self, j, flip, cj, crop):
        img = cv2.imdecode(np.frombuffer(self.jpgs[j], np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        S = img.shape[0]
        x1, y1, x2, y2 = [int(round(c * S)) for c in crop]
        img = img[y1:y2, x1:x2]
        if img.shape[:2] != (self.size, self.size):
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        if flip:
            img = img[:, ::-1]
        if cj is not None:
            b, c = cj
            img = np.clip((img - 0.5) * c + 0.5 + b, 0, 1)
        img = (img - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))

    def __getitem__(self, i):
        tr = self.tracks[i // self.K]
        k = i % self.K
        if self.train:
            rng = random.Random()
            sel = pick_frames(len(tr["idx"]), self.T, rng=rng)
        else:
            rng = random.Random(self.seed * 1000003 + i)
            sel = pick_frames(len(tr["idx"]), self.T, offset=(k + 0.5) / self.K)
        T, S = self.T, self.size
        imgs = torch.zeros(T, 3, S, S)
        fmask = torch.zeros(T, dtype=torch.bool)
        rboxes = torch.zeros(T, R_MAX, 4)
        rmask = torch.zeros(T, R_MAX, dtype=torch.bool)
        geo = torch.zeros(T, GEO_DIM)
        fcount = torch.full((T,), -1, dtype=torch.long)
        flip = self.train and rng.random() < 0.5
        cj = (rng.uniform(-0.1, 0.1), rng.uniform(0.8, 1.2)) if self.train else None
        n = len(tr["idx"])
        for t, s in enumerate(sel):
            j = tr["idx"][s]
            r = self.recs[j]
            if self.train:  # mild random crop inside the stored context crop
                sc = rng.uniform(0.85, 1.0)
                ox, oy = rng.uniform(0, 1 - sc), rng.uniform(0, 1 - sc)
                crop = (ox, oy, ox + sc, oy + sc)
            else:
                crop = (0.0, 0.0, 1.0, 1.0)
            imgs[t] = self._img(j, flip, cj, crop)
            fmask[t] = True
            riders = list(r["riders"])
            if self.rider_drop > 0:  # simulate riders the detector misses (also at val, fixed seed)
                riders = [b for b in riders if rng.random() >= self.rider_drop]
            m = 0
            for b in riders[:R_MAX]:
                x1 = (b[0] - crop[0]) / (crop[2] - crop[0]); x2 = (b[2] - crop[0]) / (crop[2] - crop[0])
                y1 = (b[1] - crop[1]) / (crop[3] - crop[1]); y2 = (b[3] - crop[1]) / (crop[3] - crop[1])
                if flip:
                    x1, x2 = 1 - x2, 1 - x1
                x1, y1, x2, y2 = [min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2)]
                if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                    continue
                rboxes[t, m] = torch.tensor([x1, y1, x2, y2]); rmask[t, m] = True; m += 1
            ux1, uy1, ux2, uy2 = r["union"]
            W, H = float(r["W"]), float(r["H"])
            geo[t] = torch.tensor([(ux2 - ux1) / W, (uy2 - uy1) / H, (ux1 + ux2) / (2 * W), (uy1 + uy2) / (2 * H),
                                   ((ux2 - ux1) * (uy2 - uy1)) / (W * H) * 10, m / 3.0, s / max(1, n - 1)])
            if r["count"] >= 1:
                fcount[t] = min(r["count"], 3) - 1  # classes: 1, 2, 3+ riders
        return {"imgs": imgs, "fmask": fmask, "rboxes": rboxes, "rmask": rmask, "geo": geo,
                "fcount": fcount, "label": torch.tensor(float(tr["label"])), "tidx": torch.tensor(i // self.K)}
