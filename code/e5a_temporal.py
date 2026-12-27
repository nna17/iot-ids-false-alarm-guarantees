"""E5a (JISA revision): temporal dependence of benign scores on the real data.

Same folds and classifier as e3_adaptive.py. For each held-out device (CICIIoT2025) or host (Farm-Flow):
  - autocorrelation of its benign scores, in time order, at lags 1, 10, 100 records, and of the alarm
    indicator 1{s > q} at the same lags; effective sample size of the indicator (n (1 - r1) / (1 + r1))
  - time split: the first half of its benign records (commissioning) gives the conformal threshold at
    alpha = 5%, the second half gives the alarm rate; the same with the halves drawn at random
    (exchangeable reference); for Farm-Flow also the alarm rate per hour of day and per capture day.
usage: python e5a_temporal.py cache/ciciiot2025 results   (env FOLDS, NAME, NJ)"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS, SEED, NJ = int(os.environ.get("FOLDS", 5)), 0, int(os.environ.get("NJ", 10))
ALPHA, LAGS, MINREC = 0.05, (1, 10, 100), 200
P = dict(num_leaves=63, learning_rate=0.05, min_child_samples=20, colsample_bytree=0.8, reg_lambda=1.0)
z = np.load(CACHE / "data.npz")
X, cat, dev, t = z["X"], z["label2"], z["device"], z["t"]
ent = z["entity"] if "entity" in z.files else dev
NAME = os.environ.get("NAME", CACHE.name)
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"


def conformal(scores, a):
    n = len(scores)
    j = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if j > n else float(np.sort(scores)[j - 1])


def acf(x, lag):
    if len(x) <= lag + 2 or np.std(x) == 0:
        return None
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def train(tr):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(tr, groups=dev[tr]))
    a, b = tr[a], tr[b]
    labs = sorted(set(cat[a]))
    yi = {c: i for i, c in enumerate(labs)}
    ya = np.array([yi[c] for c in cat[a]])
    kb = np.isin(cat[b], labs)
    cnt = np.bincount(ya, minlength=len(labs)).astype(float)
    m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=NJ, **P)
    m.fit(X[a], ya, sample_weight=(len(ya) / (len(labs) * cnt))[ya],
          eval_set=[(X[b][kb], np.array([yi[c] for c in cat[b][kb]]))],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, yi["benign"]


rng = np.random.default_rng(SEED)
res, hours, days = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    m, bi = train(tr)
    for e in np.unique(ent[te[ben[te]]]):
        i = te[ben[te] & (ent[te] == e)]
        if len(i) < MINREC:
            continue
        i = i[np.argsort(t[i], kind="stable")]
        s = 1 - m.predict_proba(X[i])[:, bi]
        h = len(i) // 2
        q = conformal(s[:h], ALPHA)
        ind = (s > q).astype(float)
        r = dict(fold=k, entity=str(e), n=len(i), fa_time=float(ind[h:].mean()))
        perm = rng.permutation(len(i))
        qr = conformal(s[perm[:h]], ALPHA)
        r["fa_random"] = float((s[perm[h:]] > qr).mean())
        for L in LAGS:
            r[f"acf_s_{L}"] = acf(s, L)
            r[f"acf_a_{L}"] = acf((s > np.quantile(s, 1 - ALPHA)).astype(float), L)
        r1 = r["acf_a_1"] or 0.0
        r["ess_ratio"] = float((1 - r1) / (1 + r1))
        res.append(r)
        tt = pd.to_datetime(t[i[h:]], unit="ms")
        for hh, dd, a_ in zip(tt.hour, tt.strftime("%Y-%m-%d"), ind[h:]):
            hours[int(hh)][0] += a_; hours[int(hh)][1] += 1
            days[dd][0] += a_; days[dd][1] += 1
    print("fold", k, "entities", len(res), flush=True)

out = dict(entities=res, by_hour={h: v[0] / v[1] for h, v in sorted(hours.items())},
           n_by_hour={h: v[1] for h, v in sorted(hours.items())},
           by_day={d: v[0] / v[1] for d, v in sorted(days.items())}, n_by_day={d: v[1] for d, v in sorted(days.items())})
json.dump(out, open(OUT / f"e5a_temporal_{NAME}.json", "w"), indent=1)
df = pd.DataFrame(res)
print(df.describe().T[["mean", "25%", "50%", "75%"]].round(3))
print("FA time split: mean %.2f%%, random split: mean %.2f%%" % (100 * df.fa_time.mean(), 100 * df.fa_random.mean()))
print("by hour:", {h: round(100 * v, 1) for h, v in out["by_hour"].items()})
print("by day:", {d: round(100 * v, 1) for d, v in out["by_day"].items()})
