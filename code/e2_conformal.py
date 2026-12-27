"""E2: fixed conformal calibration on CICIIoT2025 with device-disjoint folds.

Per outer fold (held-out device group = 'the farm'):
  classifier f (LightGBM) and isolation forest trained on the other devices (public side);
  scores s_c = 1 - p_benign, s_a = isolation-forest anomaly score, s = max(F_c(s_c), F_a(s_a)) with F from
  public benign validation data.
Calibration settings (benign alarm rate measured on the farm's later benign records):
  'public'  : calibrated on public benign validation records (other devices)
  'local'   : calibrated on the farm's first half of benign records (by time), tested on the second half
Attack alarm rate is measured on the farm's attack records, per category.
Leave-one-family-out: the same, with one attack category removed from training (classifier only; the
isolation forest never sees attacks).

usage: python e2_conformal.py cache/ciciiot2025 results"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ALPHAS = [0.001, 0.01, 0.05]
FOLDS, SEED = int(__import__("os").environ.get("FOLDS", 5)), 0
NAME = __import__("os").environ.get("NAME", CACHE.name)
R_DRAWS, R_BOOT, BLOCK_MS = 100, 1000, 60_000      # calibration redraws; bootstrap reps; 1-min blocks
rng = np.random.default_rng(SEED)
P = dict(num_leaves=63, learning_rate=0.05, min_child_samples=20, colsample_bytree=0.8, reg_lambda=1.0)

z = np.load(CACHE / "data.npz")
X, cat, dev, t = z["X"], z["label2"], z["device"], z["t"]
X = np.sign(X) * np.log1p(np.abs(X))
classes = sorted(set(cat))
ben = cat == "benign"


def qhat(cal, a):
    n = len(cal)
    k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(cal)[k - 1]


def train(tr, drop=None):
    keep = tr if drop is None else tr[cat[tr] != drop]
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(keep, groups=dev[keep]))
    a, b = keep[a], keep[b]
    labs = sorted(set(cat[a]))
    yi = {c: i for i, c in enumerate(labs)}
    ya, yb = np.array([yi[c] for c in cat[a]]), np.array([yi.get(c, 0) for c in cat[b]])
    cnt = np.bincount(ya, minlength=len(labs)).astype(float)
    m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=8, **P)
    m.fit(X[a], ya, sample_weight=(len(ya) / (len(labs) * cnt))[ya],
          eval_set=[(X[b][np.isin(cat[b], labs)], yb[np.isin(cat[b], labs)])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = yi["benign"]
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=8).fit(X[a][ben[a]])
    sc = lambda A: 1 - m.predict_proba(A)[:, bi]
    sa = lambda A: -iso.score_samples(A)
    vb = b[ben[b]]                                   # public benign validation records
    rc, ra = np.sort(sc(X[vb])), np.sort(sa(X[vb]))
    F = lambda r, v: np.searchsorted(r, v, side="right") / len(r)
    # percentiles of a finite reference tie at 1 above its maximum, which caps the threshold at strict levels;
    # a tie-break increasing in both raw scores, smaller than half a percentile step, orders those records
    eps = 0.5 / max(len(rc), len(ra))
    tb = lambda A: eps * (sc(A) + np.clip(sa(A), 0, 1)) / 2
    scores = {"clf": lambda A: sc(A), "iso": lambda A: sa(A),
              "comb": lambda A: np.maximum(F(rc, sc(A)), F(ra, sa(A))) + tb(A)}
    return scores, vb


def block_ci(alarm, idx):
    """95% interval of a benign alarm rate by block bootstrap over (device, minute) blocks: records in one
    minute of one device are correlated, so blocks, not records, are resampled."""
    key = np.array([f"{d}|{b}" for d, b in zip(dev[idx], t[idx] // BLOCK_MS)])
    _, inv = np.unique(key, return_inverse=True)
    s_blk, n_blk = np.bincount(inv, weights=alarm), np.bincount(inv)
    draws = rng.integers(0, len(n_blk), size=(R_BOOT, len(n_blk)))
    rates = s_blk[draws].sum(1) / n_blk[draws].sum(1)
    return [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))]


res = []
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    farm_ben = te[ben[te]]
    order = farm_ben[np.argsort(t[farm_ben])]
    half = len(order) // 2
    # first half by time within each device: calibrate; second half: test
    first, second = [], []
    for d in np.unique(dev[farm_ben]):
        idx = farm_ben[dev[farm_ben] == d]
        idx = idx[np.argsort(t[idx])]
        first += list(idx[: len(idx) // 2]); second += list(idx[len(idx) // 2:])
    first, second = np.array(first), np.array(second)
    farm_att = te[~ben[te]]
    for drop in [None] + [c for c in classes if c != "benign"]:
        if drop is not None and not (cat[farm_att] == drop).any():
            continue
        scores, vb = train(tr, drop)
        for sname, s in scores.items():
            cal_pub, cal_loc = s(X[vb]), s(X[first])
            s_test_b, s_att = s(X[second]), s(X[farm_att])
            for a in ALPHAS:
                for setting, cal in (("public", cal_pub), ("local", cal_loc)):
                    q = qhat(cal, a)
                    alarm = (s_test_b > q).astype(float)
                    r = dict(fold=k, drop=drop, score=sname, alpha=a, setting=setting, n_cal=len(cal),
                             benign_alarm=float(alarm.mean()), n_test_benign=len(second),
                             benign_alarm_block_ci=block_ci(alarm, second) if drop is None else None,
                             attack_alarm={c: float((s_att[cat[farm_att] == c] > q).mean())
                                           for c in classes if c != "benign" and (cat[farm_att] == c).any()})
                    res.append(r)
                if drop is None:
                    # marginal validity: redraw the local calibration set at random (exchangeable split) many
                    # times; the conformal bound concerns the mean over draws, the spread shows single draws
                    s_all = s(X[farm_ben])
                    rates = []
                    for _ in range(R_DRAWS):
                        perm = rng.permutation(len(farm_ben))
                        c_i, t_i = perm[: len(first)], perm[len(first):]
                        rates.append(float((s_all[t_i] > qhat(s_all[c_i], a)).mean()))
                    res.append(dict(fold=k, drop=None, score=sname, alpha=a, setting="local_redraw",
                                    n_cal=len(first), benign_alarm=float(np.mean(rates)),
                                    benign_alarm_sd=float(np.std(rates)),
                                    benign_alarm_p05_p95=[float(np.percentile(rates, 5)),
                                                          float(np.percentile(rates, 95))]))
        if drop is None:
            for r in res[-27:]:
                if r["alpha"] == 0.01:
                    att = np.mean(list(r["attack_alarm"].values())) if "attack_alarm" in r else float("nan")
                    print(f"fold {k} {r['score']:4s} {r['setting']:12s} a=0.01 benign_alarm={r['benign_alarm']:.4f} "
                          f"attack={att:.3f}", flush=True)
        else:
            r = [r for r in res if r["fold"] == k and r["drop"] == drop and r["alpha"] == 0.01
                 and r["setting"] == "local"]
            print(f"fold {k} LOFO {drop:10s} " + " ".join(f"{x['score']}={x['attack_alarm'][drop]:.3f}" for x in r), flush=True)
        json.dump(res, open(OUT / f"e2_{NAME}.json", "w"))
