"""Step 2: train the track-level graph model on train split, select on val."""
import argparse, csv, json, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(__file__))
from data import load_split, TrackClips
from model import TrackGNN


def ap_and_best_f1(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if labels.sum() == 0:
        return 0.0, 0.0, 0.5
    o = np.argsort(-scores)
    s, l = scores[o], labels[o]
    tp = np.cumsum(l); fp = np.cumsum(1 - l)
    prec = tp / (tp + fp); rec = tp / l.sum()
    ap = float(np.sum(prec * l) / l.sum())
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    k = int(np.argmax(f1))
    thr = float((s[k] + s[k + 1]) / 2) if k + 1 < len(s) else float(s[k] - 1e-6)
    return ap, float(f1[k]), thr


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict_tracks(model, loader, n_tracks, dev, amp, return_counts=False):
    model.eval()
    acc, cnt = np.zeros(n_tracks), np.zeros(n_tracks)
    p3max, p3sum, p3n = np.zeros(n_tracks), np.zeros(n_tracks), np.zeros(n_tracks)
    for b in loader:
        b = to_dev(b, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16 if dev.type == "cpu" else torch.float16, enabled=amp):
            logit, cl = model(b["imgs"], b["fmask"], b["rboxes"], b["rmask"], b["geo"])
        p = torch.sigmoid(logit.float()).cpu().numpy()
        idx = b["tidx"].cpu().numpy()
        np.add.at(acc, idx, p); np.add.at(cnt, idx, 1)
        if return_counts:   # per-frame P(3+ riders) from the auxiliary count head
            q = torch.softmax(cl.float().view(len(idx), -1, 3), -1)[..., 2]
            m = b["fmask"].view(len(idx), -1)
            q = torch.where(m, q, torch.zeros_like(q))
            np.maximum.at(p3max, idx, q.max(1).values.cpu().numpy())
            np.add.at(p3sum, idx, q.sum(1).cpu().numpy()); np.add.at(p3n, idx, m.sum(1).cpu().numpy())
    if return_counts:
        return acc / np.maximum(cnt, 1), p3max, p3sum / np.maximum(p3n, 1)
    return acc / np.maximum(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--no_gnn", action="store_true")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone_lr_mult", type=float, default=0.1)
    ap.add_argument("--count_w", type=float, default=0.5)
    ap.add_argument("--pos_frac", type=float, default=0.3, help="fraction of triple-riding tracks per batch")
    ap.add_argument("--rider_drop", type=float, default=0.3)
    ap.add_argument("--val_clips", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: cap steps per epoch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    splits = json.load(open(os.path.join(a.data, "splits.json")))
    tr_t, tr_j, tr_r = load_split(a.data, splits["train"])
    va_t, va_j, va_r = load_split(a.data, splits["val"])
    print(f"train tracks={len(tr_t)} (TR={sum(t['label'] for t in tr_t)})  "
          f"val tracks={len(va_t)} (TR={sum(t['label'] for t in va_t)})", flush=True)

    ds_tr = TrackClips(tr_t, tr_j, tr_r, T=a.T, size=a.size, train=True, rider_drop=a.rider_drop)
    ds_va = TrackClips(va_t, va_j, va_r, T=a.T, size=a.size, train=False, rider_drop=a.rider_drop,
                       clips_per_track=a.val_clips, seed=a.seed)
    labels = np.array(ds_tr.labels())
    npos = max(1, labels.sum()); nneg = max(1, len(labels) - labels.sum())
    w = np.where(labels == 1, a.pos_frac / npos, (1 - a.pos_frac) / nneg)
    dw = float(os.environ.get("DOM_W", "1"))   # oversample tracks from the test-like recording period (Nov 2021)
    if dw != 1:
        w = w * np.where([t["video"].startswith(os.environ.get("DOM_PREFIX", "202111")) for t in tr_t], dw, 1.0)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                       pin_memory=amp, drop_last=True, persistent_workers=a.workers > 0)
    dl_va = DataLoader(ds_va, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=amp)

    model = TrackGNN(a.backbone, bool(a.pretrained), d=a.dim, layers=a.layers, no_gnn=a.no_gnn).to(dev)
    bb = list(model.stem.parameters()) + list(model.layer4.parameters())
    bb_ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr * a.backbone_lr_mult}, {"params": rest, "lr": a.lr}],
                            weight_decay=1e-4)
    steps_per_epoch = len(dl_tr) if not a.max_steps else min(a.max_steps, len(dl_tr))
    total = max(1, a.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * a.backbone_lr_mult, a.lr],
                                                total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    log = open(os.path.join(a.out, "log.csv"), "w", newline="")
    wr = csv.writer(log); wr.writerow(["epoch", "loss", "val_ap", "val_f1", "val_thr", "sec"])
    best = -1
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); losses = []
        for step, b in enumerate(dl_tr):
            if a.max_steps and step >= a.max_steps:
                break
            b = to_dev(b, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logit, cl = model(b["imgs"], b["fmask"], b["rboxes"], b["rmask"], b["geo"])
            loss = F.binary_cross_entropy_with_logits(logit.float(), b["label"])
            fc = b["fcount"].view(-1)
            if (fc >= 0).any():
                loss = loss + a.count_w * F.cross_entropy(cl.float().view(-1, 3), fc, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps_per_epoch} loss {np.mean(losses[-50:]):.4f}", flush=True)
        probs = predict_tracks(model, dl_va, len(va_t), dev, amp)
        vap, vf1, thr = ap_and_best_f1(probs, [t["label"] for t in va_t])
        sec = time.time() - t0
        print(f"== epoch {ep}: loss {np.mean(losses):.4f} val AP {vap:.4f} val F1 {vf1:.4f} thr {thr:.3f} ({sec:.0f}s)", flush=True)
        wr.writerow([ep, np.mean(losses), vap, vf1, thr, sec]); log.flush()
        if vap > best:
            best = vap
            torch.save({"model": model.state_dict(), "args": vars(a), "threshold": thr, "val_ap": vap,
                        "val_f1": vf1, "epoch": ep}, os.path.join(a.out, "best.pt"))
    print(f"best val AP {best:.4f}; checkpoint at {os.path.join(a.out, 'best.pt')}")


if __name__ == "__main__":
    main()
