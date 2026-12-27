"""E4: alert windows, daily budgets, and edge cost.

Per outer fold (held-out device group or capture month = 'the farm'), classifier score s = 1 - p_benign.
Each entity's benign records, in time order, are split into thirds:
  P1 -> record threshold q (conformal, level A_REC), pooled over entities
  P2 -> window threshold h (alarm count per entity window), disjoint from P1 (Section 5.4)
  P3 -> test (false alerts)
Budgets: certified (B >= floor N_day/(n_w+1); conformal threshold at level B/N_day) and estimated (B below the
floor; binomial tail with the per-record alarm rate of P2, assumes independent records).
Calibration modes: pooled (all entities), grouped (device type; CICIIoT2025 only), per entity.
Detection: per-class alert recall (attack windows that alert) vs record-level recall (H4), time to first alert.
Edge cost: single-thread latency per record and model size.

usage: python e4_alerts.py cache/ciciiot2025 results WIN_MS[,WIN_MS] [name]"""
import json
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import binom
from sklearn.model_selection import GroupKFold

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WINS = [int(w) for w in sys.argv[3].split(",")]
NAME = sys.argv[4] if len(sys.argv) > 4 else CACHE.name
A_REC, SEED = 0.01, 0
LOW_RATE = {"mitm", "recon", "bruteforce", "web", "Arp_Spoofing", "Port_Scanning"}

z = np.load(CACHE / "data.npz")
X, cat, grp, t = z["X"], z["label2"], z["device"], z["t"]
ent = z["entity"] if "entity" in z.files else grp
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"
def kind(name):
    """device kind for grouped calibration: smart plug, camera, sensor, or network device"""
    n = str(name)
    return "plug" if n.startswith("plug") else "camera" if "camera" in n else "sensor" if "sensor" in n else "network"


dtype = np.array([kind(e) for e in ent]) if "entity" not in z.files else None
folds = min(5, len(np.unique(grp)))


def conformal(scores, a):
    n = len(scores)
    j = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if j > n else float(np.sort(scores)[j - 1])


def windows(idx, s, q, win):
    """per-window alarm counts, window sizes, entity, start time, and member records"""
    w = t[idx] // win
    key = np.array([f"{e}|{x}" for e, x in zip(ent[idx], w)])
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv, weights=(s[idx] > q).astype(float))
    size = np.bincount(inv)
    e_of = np.array([k.split("|")[0] for k in uk])
    start = np.array([int(k.split("|")[1]) * win for k in uk])
    return cnt, size, e_of, start, inv


res = []
for k, (tr, te) in enumerate(GroupKFold(folds, shuffle=True, random_state=SEED).split(X, cat, grp)):
    labs = sorted(set(cat[tr])); yi = {c: i for i, c in enumerate(labs)}
    y = np.array([yi[c] for c in cat[tr]]); cw = np.bincount(y).astype(float)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8)
    t0 = time.time(); m.fit(X[tr], y, sample_weight=(len(y) / (len(labs) * cw))[y]); t_train = time.time() - t0
    s = np.full(len(X), np.nan); s[te] = 1 - m.predict_proba(X[te])[:, yi["benign"]]
    # ---- thirds per entity
    P1, P2, P3 = [], [], []
    for e in np.unique(ent[te[ben[te]]]):
        i = te[ben[te] & (ent[te] == e)]; i = i[np.argsort(t[i])]
        a, b = len(i) // 3, 2 * len(i) // 3
        P1 += list(i[:a]); P2 += list(i[a:b]); P3 += list(i[b:])
    P1, P2, P3 = map(lambda v: np.array(v, int), (P1, P2, P3))
    q = conformal(s[P1], A_REC)
    att = te[~ben[te]]
    rec_recall = {c: float((s[att[cat[att] == c]] > q).mean()) for c in np.unique(cat[att])}
    for win in WINS:
        c2, n2, e2, _, _ = windows(P2, s, q, win)
        c3, n3, e3, st3, _ = windows(P3, s, q, win)
        ca, na, ea, sta, inva = windows(att, s, q, win)
        # class of an attack window: majority class of its records
        wcls = np.array([max(set(cat[att][inva == j]), key=list(cat[att][inva == j]).count) for j in range(len(ca))])
        ents = np.unique(e3)
        span = {e: max((t[P3][ent[P3] == e].max() - t[P3][ent[P3] == e].min()) / 1000, win / 1000) for e in ents}
        test_days = {e: span[e] / 86400 for e in ents}
        n_day = len(ents) * 86400 / (win / 1000)               # entity windows per day, whole farm
        modes = {"pooled": {e: np.arange(len(c2)) for e in ents},
                 "per_entity": {e: np.where(e2 == e)[0] for e in ents}}
        if dtype is not None:
            dt_of = {e: dtype[np.where(ent == e)[0][0]] for e in ents}
            modes["grouped"] = {e: np.where(np.isin(e2, [x for x in ents if dt_of[x] == dt_of[e]]))[0] for e in ents}
        for mode, cal_idx in modes.items():
            n_w = {e: len(cal_idx[e]) for e in ents}
            # certified floor: smallest per-entity-window level reachable, scaled to a farm day
            floor = float(np.mean([n_day / (n_w[e] + 1) if n_w[e] else np.inf for e in ents]))
            for B in sorted({1.0, 5.0, floor, 2 * floor, 5 * floor}):
                a_w = B / n_day
                certified = all(n_w[e] and a_w >= 1 / (n_w[e] + 1) for e in ents)
                h = {}
                for e in ents:
                    ci = cal_idx[e]
                    if certified:
                        h[e] = conformal(c2[ci], a_w)
                    else:                                       # estimate: binomial tail, independent records
                        p_hat = c2[ci].sum() / max(n2[ci].sum(), 1)
                        h[e] = ("binom", p_hat, a_w)
                def alert(cnt, size, e_arr):
                    out = np.zeros(len(cnt), bool)
                    for j, (c_, n_, e_) in enumerate(zip(cnt, size, e_arr)):
                        hh = h.get(e_)
                        if hh is None:
                            hh = h[ents[0]]
                        if isinstance(hh, tuple):
                            _, p_hat, aw = hh
                            out[j] = binom.sf(c_ - 1, n_, p_hat) <= aw if c_ > 0 else False
                        else:
                            out[j] = c_ > hh
                    return out
                fa = alert(c3, n3, e3)
                fa_day = float(sum(fa[e3 == e].sum() / test_days[e] for e in ents))
                al = alert(ca, na, ea)
                recall = {c: float(al[wcls == c].mean()) for c in np.unique(wcls)}
                # time to first alert per (entity, class): first alerting window minus first attack window
                ttfa = []
                for e_ in np.unique(ea):
                    for c in np.unique(wcls[ea == e_]):
                        sel = (ea == e_) & (wcls == c)
                        if al[sel].any():
                            ttfa.append((sta[sel][al[sel]].min() - sta[sel].min()) / 1000)
                res.append(dict(fold=k, win_s=win / 1000, mode=mode, budget=B, certified=bool(certified),
                                floor=floor, n_day=n_day, entities=len(ents), q=q,
                                false_alerts_per_day=fa_day, alert_recall=recall, record_recall=rec_recall,
                                ttfa_median_s=float(np.median(ttfa)) if ttfa else None))
                print(f"fold {k} win {win/1000:>4.0f}s {mode:10s} B {B:8.1f}/day {'cert' if certified else 'est '} "
                      f"observed {fa_day:8.1f}/day  floor {floor:8.1f}", flush=True)
    # ---- edge cost (single thread)
    if k == 0:
        m1 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=1)
        m1.fit(X[tr], y)
        xb = X[te][:10_000]
        t0 = time.perf_counter(); m1.predict_proba(xb); batch = (time.perf_counter() - t0) / len(xb)
        t0 = time.perf_counter()
        for i in range(200):
            m1.predict_proba(xb[i:i + 1])
        single = (time.perf_counter() - t0) / 200
        size = len(m1.booster_.model_to_string().encode())
        res.append(dict(kind="edge", latency_batch_us=batch * 1e6, latency_single_ms=single * 1e3,
                        model_bytes=size, train_s=t_train, n_features=X.shape[1]))
        print(f"edge: batch {batch*1e6:.1f} us/record, single {single*1e3:.2f} ms/record, model {size/1e6:.2f} MB",
              flush=True)
    json.dump(res, open(OUT / f"e4_{NAME}.json", "w"), indent=1)
print("done")
