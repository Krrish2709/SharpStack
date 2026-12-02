"""Combiner: per-track logistic regression on VAL over
   model probability (mean over the given runs) + detector rider-count evidence + track length / confidence.
Val scores are out-of-fold (5-fold, grouped by video) so the operating point chosen later on val is honest;
the model refit on all val tracks scores test. Output = a pseudo run dir with pred_val/_probs.json and
pred_test/_probs.json, scored by evaluation/evaluate_dashcop.py exactly like a trained run.
  python combiner/combiner.py --data DATA --runs RUN1,RUN2 --out DIR
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("RIDESAFE_ROOT", "."), "classifier"))
from data import load_split  # noqa: E402


class LogisticRegression:   # numpy L2 logistic regression, class-balanced (same role as sklearn's)
    def __init__(self, C=1.0, **_):
        self.C = C

    def fit(self, X, y):
        Xb = np.hstack([X, np.ones((len(X), 1))]); w = np.zeros(Xb.shape[1])
        sw = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
        for _ in range(3000):
            p = 1 / (1 + np.exp(-Xb @ w)); g = Xb.T @ (sw * (p - y)) / len(y); g[:-1] += w[:-1] / (self.C * len(y))
            w -= 0.5 * g
        self.w = w; self.coef_ = w[None, :-1]; return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.hstack([X, np.ones((len(X), 1))]) @ self.w)); return np.stack([1 - p, p], 1)


def GroupKFold(k):
    class G:
        def split(self, X, y, g):
            u = np.unique(g); rng = np.random.RandomState(0); rng.shuffle(u)
            for f in range(k):
                te = np.isin(g, u[f::k]); yield np.where(~te)[0], np.where(te)[0]
    return G()

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--no_model", action="store_true", help="detector evidence only (ablation)")
ap.add_argument("--no_p3", action="store_true", help="ignore per-frame count features")
ap.add_argument("--per_model", action="store_true", help="one feature per model (its logit) instead of the mean (used by TrackStack and SharpStack)")
ap.add_argument("--agree", action="store_true", help="also max model score and fraction of models above 0.5")
a = ap.parse_args()
SPL = json.load(open(os.path.join(a.data, "splits.json")))
runs = a.runs.split(",")


def feats(S):
    tracks, _, recs = load_split(a.data, SPL[S])
    js = [json.load(open(os.path.join(r, f"pred_{S}", "_probs.json"))) for r in runs]
    probs = [j["track_probs"] for j in js]
    p3 = [(j["track_p3max"], j["track_p3mean"]) for j in js if "track_p3max" in j]   # per-frame count evidence
    X, y, keys, vids = [], [], [], []
    for t in tracks:
        k = f"{t['video']}|{t['track']}"
        na = np.array([recs[j].get("n_assoc", len(recs[j]["riders"])) for j in t["idx"]], float)
        sc = np.array([recs[j].get("score", 0.5) for j in t["idx"]], float)
        p = np.clip(np.mean([pr.get(k, 0.0) for pr in probs]), 1e-4, 1 - 1e-4)
        f = [np.log(p / (1 - p))] if not a.no_model else []
        if a.per_model:
            f = [float(np.log(np.clip(pr.get(k, 0.0), 1e-4, 1 - 1e-4) / (1 - np.clip(pr.get(k, 0.0), 1e-4, 1 - 1e-4)))) for pr in probs]
        if a.agree:
            ps = np.array([pr.get(k, 0.0) for pr in probs]); pm = np.clip(ps.max(), 1e-4, 1 - 1e-4)
            f += [np.log(pm / (1 - pm)), (ps > 0.5).mean()]
        f += [na.max(), (na >= 3).mean(), (na >= 3).sum(), na.mean(), np.log1p(len(t["idx"])), sc.mean()]
        if p3 and not a.no_p3:
            f += [np.mean([a_.get(k, 0.0) for a_, _ in p3]), np.mean([b_.get(k, 0.0) for _, b_ in p3])]
        X.append(f); y.append(t["label"]); keys.append(k); vids.append(t["video"])
    return np.array(X), np.array(y), keys, np.array(vids)


Xv, yv, kv, gv = feats("val"); Xt, yt, kt, _ = feats("test")
mu, sd = Xv.mean(0), Xv.std(0) + 1e-6
Xv, Xt = (Xv - mu) / sd, (Xt - mu) / sd
oof = np.zeros(len(yv))
for tr, te in GroupKFold(5).split(Xv, yv, gv):
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xv[tr], yv[tr])
    oof[te] = m.predict_proba(Xv[te])[:, 1]
m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xv, yv)
pt = m.predict_proba(Xt)[:, 1]
print("coef", np.round(m.coef_, 3).tolist(), "val pos", int(yv.sum()), "test pos", int(yt.sum()))
for S, k, p in (("val", kv, oof), ("test", kt, pt)):
    os.makedirs(os.path.join(a.out, f"pred_{S}"), exist_ok=True)
    json.dump({"threshold": 0.5, "track_probs": dict(zip(k, map(float, p)))}, open(os.path.join(a.out, f"pred_{S}", "_probs.json"), "w"))
print("wrote", a.out)
