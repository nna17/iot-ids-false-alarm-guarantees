"""E5b: two-level device calibration with a guarantee on the TRUE false-alarm rate of a new device (review 10).

Per calibration device g with m benign records (all devices subsampled to a common m), u_g is the k-th smallest
score with k the smallest integer such that P(Bin(m, 1-alpha) <= k-1) >= 1-eta. Then P(u_g >= q*_g) >= 1-eta,
q*_g the device's true (1-alpha)-quantile (independent records). The threshold for a device without history is
the ceil((K+1)(1-beta))-th smallest of u_1..u_K. If devices are exchangeable, a new device's true alarm rate
exceeds alpha with probability at most beta + eta.

Compared on the same new devices (cross-fitted exactly as e5_group_calib.py):
  pooled            : conformal threshold at alpha on pooled calibration records
  pooled_matchFA    : pooled threshold at the stricter level whose mean new-device FA equals that of tol (post hoc)
  pooled_matchRec   : pooled threshold at the level whose mean recall equals that of tol (post hoc)
  group             : order statistic of per-device conformal thresholds (Proposition, expectation version)
  tol               : two-level tolerance threshold (beta, eta)
  tol_type          : tol computed only from calibration devices of the same device type
New-device false-alarm rate is estimated on ALL its benign records (no own data is used by these rules).
Uncertainty: bootstrap over devices (a device's evaluations resampled together).

usage: python e5b_group_tolerance.py cache/ciciiot2025 results"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import binom
from sklearn.model_selection import GroupKFold

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NAME = os.environ.get("NAME", CACHE.name)
SEED, MIN_N = 0, 40
SETTINGS = [(0.05, 0.1, 0.1), (0.05, 0.1, 0.05), (0.05, 0.2, 0.05), (0.01, 0.1, 0.1), (0.01, 0.2, 0.05)]
if os.environ.get("SWEEP"):
    SETTINGS = [(a, b, e) for a in (0.01, 0.02, 0.05, 0.10) for b in (0.1, 0.2, 0.3) for e in (0.05, 0.1)]

z = np.load(CACHE / "data.npz", allow_pickle=True)
X, cat, grp = z["X"], z["label2"], z["device"]
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"
rng = np.random.default_rng(SEED)


def kind(name):
    n = str(name)
    return "plug" if n.startswith("plug") else "camera" if "camera" in n else "sensor" if "sensor" in n else "network"


def conformal(sc, a):
    n = len(sc); j = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if j > n else float(np.sort(sc)[j - 1])


def tol_rank(m, a, eta):
    """smallest k with P(Bin(m,1-a) <= k-1) >= 1-eta (k-th order statistic upper-bounds the (1-a)-quantile)"""
    ks = np.arange(1, m + 1)
    ok = binom.cdf(ks - 1, m, 1 - a) >= 1 - eta
    return int(ks[ok][0]) if ok.any() else None


def fit_score(tr, te):
    labs = sorted(set(cat[tr])); yi = {c: i for i, c in enumerate(labs)}
    y = np.array([yi[c] for c in cat[tr]]); cnt = np.bincount(y).astype(float)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8)
    m.fit(X[tr], y, sample_weight=(len(y) / (len(labs) * cnt))[y])
    return 1 - m.predict_proba(X[te])[:, yi["benign"]]


def order_stat(vals, be):
    v = np.sort(np.asarray(vals)); K = len(v)
    r = int(np.ceil((K + 1) * (1 - be)))
    return np.inf if r > K else float(v[r - 1])


res = []
MODE = os.environ.get("MODE", "device")


def evaluate(cal, new, meta):
    """cal: name -> benign scores of calibration groups; new: name -> (benign scores, attack scores)"""
    m_common = min(len(v) for v in cal.values())
    cal_sub = {d: rng.choice(v, m_common, replace=False) for d, v in cal.items()}
    pooled_scores = np.concatenate(list(cal.values()))
    for a, be, eta in SETTINGS:
        kk = tol_rank(m_common, a, eta)
        u = {d: (np.inf if kk is None else float(np.sort(v)[kk - 1])) for d, v in cal_sub.items()}
        qg = {d: conformal(v, a) for d, v in cal.items()}
        thr_tol = order_stat(list(u.values()), be)
        thr_grp = order_stat(list(qg.values()), be)
        thr_pool = conformal(pooled_scores, a)
        # prospective pooled baseline: the largest pooled level (grid) at which at most a share beta of the
        # CALIBRATION groups exceed alpha, judged on their own records (no new-group data, no guarantee)
        thr_tuned = conformal(pooled_scores, 0.0025)
        for a2 in np.round(np.arange(a, 0.0024, -0.0025), 4):
            q2 = conformal(pooled_scores, a2)
            if np.mean([(v > q2).mean() > a for v in cal.values()]) <= be:
                thr_tuned = q2; break
        for d, (b, att) in new.items():
            same = [x for x in u if kind(x) == kind(d)]
            thr_type = order_stat([u[x] for x in same], be) if same else np.inf
            rules = {"pooled": thr_pool, "pooled_tuned_cal": thr_tuned, "group": thr_grp, "tol": thr_tol,
                     "tol_type": thr_type}
            for a2 in np.round(np.arange(0.0025, a + 1e-9, 0.0025), 4):
                rules[f"pooled_a{a2}"] = conformal(pooled_scores, a2)
            for r, q in rules.items():
                res.append(dict(meta, device=str(d), kind=kind(d), alpha=a, beta=be, eta=eta, rule=r, K=len(cal),
                                K_type=len(same), m=m_common, k_rank=kk, threshold=q,
                                benign_alarm=float((b > q).mean()),
                                recall=float((att > q).mean()) if len(att) else None))
    return m_common


if MODE == "device":
    for k, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED).split(X, cat, grp)):
        others = rng.permutation(np.unique(grp[tr]))
        H = [others[: len(others) // 2], others[len(others) // 2:]]
        test_devs = np.unique(grp[te])
        for h in range(2):
            cal_devs = H[1 - h]
            idx = np.where(np.isin(grp, np.concatenate([cal_devs, test_devs])))[0]
            s = np.full(len(X), np.nan); s[idx] = fit_score(np.where(np.isin(grp, H[h]))[0], idx)
            cal = {d: s[ben & (grp == d)] for d in cal_devs if (ben & (grp == d)).sum() >= MIN_N}
            new = {d: (s[ben & (grp == d)], s[~ben & (grp == d)]) for d in test_devs
                   if (ben & (grp == d)).sum() >= MIN_N}
            m_ = evaluate(cal, new, dict(fold=k, half=h))
            print(f"fold {k} half {h}: K={len(cal)} m_common={m_}", flush=True)
else:
    # Farm-Flow: hosts are the groups; out-of-fold scores from month-disjoint models; leave-one-host-out
    # within a capture month (the hosts of one month are scored by the same model)
    ent = z["entity"]
    s = np.full(len(X), np.nan)
    for tr, te in GroupKFold(len(np.unique(grp)), shuffle=True, random_state=SEED).split(X, cat, grp):
        s[te] = fit_score(tr, te)
    for mth in np.unique(grp):
        in_m = grp == mth
        hosts = [h for h in np.unique(ent[in_m & ben]) if (ben & in_m & (ent == h)).sum() >= MIN_N]
        for h in hosts:
            cal = {w: s[ben & in_m & (ent == w)] for w in hosts if w != h}
            new = {h: (s[ben & in_m & (ent == h)], s[~ben & in_m & (ent == h)])}
            m_ = evaluate(cal, new, dict(month=str(mth)))
        print(f"month {mth}: {len(hosts)} hosts", flush=True)
json.dump(res, open(OUT / f"e5b_tol_{NAME}.json", "w"))

# ---------------------------------------------------------------- summary with device-bootstrap intervals
def summarize(L, a):
    devs = sorted({x["device"] for x in L})
    by = {d: [x for x in L if x["device"] == d] for d in devs}
    def stats(D):
        E = [x for d in D for x in by[d]]
        fa = np.array([x["benign_alarm"] for x in E]); rc = [x["recall"] for x in E if x["recall"] is not None]
        return (fa > a).mean(), fa.mean(), (np.mean(rc) if rc else np.nan)
    pt = stats(devs)
    bs = np.array([stats(list(rng.choice(devs, len(devs), replace=True))) for _ in range(1000)])
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    return pt, lo, hi, len(devs)


print("\nalpha beta eta rule            share>alpha [95% CI]        meanFA   recall    devices")
summ = []
for a, be, eta in SETTINGS:
    L = [x for x in res if x["alpha"] == a and x["beta"] == be and x["eta"] == eta]
    tolL = [x for x in L if x["rule"] == "tol"]
    fa_t = np.mean([x["benign_alarm"] for x in tolL]); rc_t = np.mean([x["recall"] for x in tolL if x["recall"] is not None])
    grid = sorted({x["rule"] for x in L if x["rule"].startswith("pooled_a")}, key=lambda r: float(r[8:]))
    mfa = {r: np.mean([x["benign_alarm"] for x in L if x["rule"] == r]) for r in grid}
    mrc = {r: np.mean([x["recall"] for x in L if x["rule"] == r and x["recall"] is not None]) for r in grid}
    rFA = min(grid, key=lambda r: abs(mfa[r] - fa_t)); rRC = min(grid, key=lambda r: abs(mrc[r] - rc_t))
    for lab, rule in [("pooled", "pooled"), (f"pooled_matchFA({rFA[8:]})", rFA), (f"pooled_matchRec({rRC[8:]})", rRC),
                      ("pooled_tuned_cal", "pooled_tuned_cal"), ("group", "group"), ("tol", "tol"),
                      ("tol_type", "tol_type")]:
        pt, lo, hi, nd = summarize([x for x in L if x["rule"] == rule], a)
        summ.append(dict(alpha=a, beta=be, eta=eta, rule=lab, share=pt[0], share_lo=lo[0], share_hi=hi[0],
                         fa=pt[1], recall=pt[2], recall_lo=lo[2], recall_hi=hi[2], devices=nd))
        print(f"{a:.2f} {be:.2f} {eta:.2f} {lab:24s} {100*pt[0]:5.1f} [{100*lo[0]:4.1f}, {100*hi[0]:4.1f}]   "
              f"{100*pt[1]:6.2f}   {100*pt[2]:5.1f} [{100*lo[2]:4.1f},{100*hi[2]:4.1f}]  {nd}")
json.dump(summ, open(OUT / f"e5b_tol_{NAME}_summary.json", "w"), indent=1)
sweep = []
for a, be, eta in SETTINGS:
    L = [x for x in res if x["alpha"] == a and x["beta"] == be and x["eta"] == eta]
    for rule in sorted({x["rule"] for x in L}):
        E = [x for x in L if x["rule"] == rule]
        fa = np.array([x["benign_alarm"] for x in E]); rc = [x["recall"] for x in E if x["recall"] is not None]
        sweep.append(dict(alpha=a, beta=be, eta=eta, rule=rule, share=float((fa > a).mean()),
                          fa=float(fa.mean()), recall=float(np.mean(rc)) if rc else None,
                          infinite=float(np.mean([not np.isfinite(x["threshold"]) for x in E])), n=len(E)))
json.dump(sweep, open(OUT / f"e5b_tol_{NAME}_sweep.json", "w"), indent=1)
print("done")
