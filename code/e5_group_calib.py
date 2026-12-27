"""E5: group-level calibration for new devices and new capture sessions.

A threshold calibrated on pooled benign records of other devices or sessions holds the false-alarm level only on
average over records; a new device or session can be far above it. Group-level calibration treats devices
(or sessions) as the exchangeable units: each calibration group g gives its own conformal threshold q_g at level
alpha, and the threshold for a new group is the ceil((K+1)(1-beta))-th smallest of the K values q_g. If groups are
exchangeable, a new group's own level-alpha threshold exceeds it with probability at most beta, so a new device
starts within its false-alarm level with probability at least 1-beta, before any of its own traffic is seen.
This needs K >= 1/beta - 1 calibration groups.

Rules compared, for a group with no data of its own:
  pooled  : conformal threshold at alpha on all benign records of the calibration groups
  group   : group-level threshold at (alpha, beta)
  own     : conformal threshold on the first half (in time) of the new group's own benign records (needs data)
Evaluation: benign alarm rate on the second half of each new group's benign records; share of new groups whose
rate exceeds alpha; recall on the group's attack records.

CICIIoT2025 (groups = devices): outer device-disjoint folds; the non-test devices are split in two halves; a
classifier trained on one half scores the benign records of the other half (calibration groups) and the test
devices, so calibration groups never train the classifier that scores them.
Farm-Flow (groups = capture sessions, contiguous benign periods separated by > 30 min): out-of-fold scores from
month-disjoint models; leave-one-session-out among sessions scored by the same model.

usage: python e5_group_calib.py cache/ciciiot2025 results [GAP_MS]"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NAME = os.environ.get("NAME", CACHE.name)
MODE = os.environ.get("MODE", "device")            # device (CICIIoT2025) or session (Farm-Flow)
GAP_MS = int(sys.argv[3]) if len(sys.argv) > 3 else 1_800_000
ALPHAS, BETAS, SEED, MIN_N = [0.01, 0.05], [0.1, 0.2], 0, 40

z = np.load(CACHE / "data.npz", allow_pickle=True)
X, cat, grp, t = z["X"], z["label2"], z["device"], z["t"]
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"
rng = np.random.default_rng(SEED)


def conformal(scores, a):
    n = len(scores)
    j = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if j > n else float(np.sort(scores)[j - 1])


def fit_score(tr, te):
    labs = sorted(set(cat[tr])); yi = {c: i for i, c in enumerate(labs)}
    y = np.array([yi[c] for c in cat[tr]]); cnt = np.bincount(y).astype(float)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8)
    m.fit(X[tr], y, sample_weight=(len(y) / (len(labs) * cnt))[y])
    return 1 - m.predict_proba(X[te])[:, yi["benign"]]


def halves_time(idx):
    idx = idx[np.argsort(t[idx])]
    return idx[: len(idx) // 2], idx[len(idx) // 2:]


KS = [int(k) for k in os.environ.get("KS", "0").split(",")]       # 0 = all calibration groups


def evaluate(s, cal_groups, new_groups, unit):
    out = []
    names = list(cal_groups)
    for Ksub in KS:
        sub = names if Ksub == 0 or Ksub >= len(names) else list(rng.choice(names, Ksub, replace=False))
        r = _evaluate(s, {g: cal_groups[g] for g in sub}, new_groups, unit)
        for x in r:
            x["K_requested"] = Ksub
        out += r
    return out


def _evaluate(s, cal_groups, new_groups, unit):
    """cal_groups / new_groups: dict name -> (benign idx, attack idx); s: score array (nan outside scored set)"""
    out = []
    pooled_scores = np.concatenate([s[b] for b, _ in cal_groups.values()])
    for a in ALPHAS:
        qg = np.array([conformal(s[b], a) for b, _ in cal_groups.values() if len(b) >= MIN_N])
        K = int(np.isfinite(qg).sum())
        q_pool = conformal(pooled_scores, a)
        for g, (b, att) in new_groups.items():
            if len(b) < 2 * MIN_N:
                continue
            first, second = halves_time(b)
            rules = {"pooled": q_pool, "own": conformal(s[first], a)}
            for be in BETAS:
                rank = int(np.ceil((K + 1) * (1 - be)))
                rules[f"group_b{be}"] = np.inf if rank > K else float(np.sort(qg[np.isfinite(qg)])[rank - 1])
            for r, q in rules.items():
                out.append(dict(unit=unit, group=str(g), alpha=a, rule=r, K=K, threshold=q,
                                benign_alarm=float((s[second] > q).mean()),
                                recall=float((s[att] > q).mean()) if len(att) else None,
                                n_test=int(len(second)), n_att=int(len(att))))
    return out


res = []
if MODE == "device":
    for k, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED).split(X, cat, grp)):
        others = rng.permutation(np.unique(grp[tr]))
        H = [others[: len(others) // 2], others[len(others) // 2:]]
        test_devs = np.unique(grp[te])
        for h in range(2):
            train_idx = np.where(np.isin(grp, H[h]))[0]
            cal_devs = H[1 - h]
            score_idx = np.where(np.isin(grp, np.concatenate([cal_devs, test_devs])))[0]
            s = np.full(len(X), np.nan); s[score_idx] = fit_score(train_idx, score_idx)
            cal = {d: (np.where(ben & (grp == d))[0], np.array([], int)) for d in cal_devs}
            new = {d: (np.where(ben & (grp == d))[0], np.where(~ben & (grp == d))[0]) for d in test_devs}
            r = evaluate(s, cal, new, "device")
            for x in r:
                x.update(fold=k, half=h)
            res += r
            print(f"fold {k} half {h}: {len(cal)} calibration devices, {len(new)} new devices", flush=True)
elif MODE == "entity":
    # Farm-Flow hosts as groups, scored out of fold by month-disjoint models; leave-one-host-out within a month
    ent = z["entity"]
    s = np.full(len(X), np.nan)
    for tr, te in GroupKFold(len(np.unique(grp)), shuffle=True, random_state=SEED).split(X, cat, grp):
        s[te] = fit_score(tr, te)
    for mth in np.unique(grp):
        in_m = grp == mth
        hosts = [h for h in np.unique(ent[in_m & ben]) if (ben & in_m & (ent == h)).sum() >= 2 * MIN_N]
        for h in hosts:
            cal = {w: (np.where(ben & in_m & (ent == w))[0], np.array([], int)) for w in hosts if w != h}
            new = {h: (np.where(ben & in_m & (ent == h))[0], np.where(~ben & in_m & (ent == h))[0])}
            r = evaluate(s, cal, new, "host")
            for x in r:
                x.update(month=str(mth))
            res += r
        print(f"month {mth}: {len(hosts)} hosts with enough benign records", flush=True)
else:
    # sessions: contiguous benign periods; scored out of fold by month-disjoint models
    s = np.full(len(X), np.nan)
    for tr, te in GroupKFold(len(np.unique(grp)), shuffle=True, random_state=SEED).split(X, cat, grp):
        s[te] = fit_score(tr, te)
    order = np.argsort(t)
    gaps = np.r_[0, np.cumsum(np.diff(t[order]) > GAP_MS)]
    sess = np.empty(len(t), int); sess[order] = gaps
    for mth in np.unique(grp):
        in_m = grp == mth
        sessions = [v for v in np.unique(sess[in_m]) if (ben & in_m & (sess == v)).sum() >= 2 * MIN_N]
        for v in sessions:
            cal = {w: (np.where(ben & in_m & (sess == w))[0], np.array([], int)) for w in sessions if w != v}
            new = {v: (np.where(ben & in_m & (sess == v))[0], np.where(~ben & in_m & (sess == v))[0])}
            r = evaluate(s, cal, new, "session")
            for x in r:
                x.update(month=str(mth))
            res += r
        print(f"month {mth}: {len(sessions)} sessions with enough benign records", flush=True)
    # pooled over months as well: all sessions, leave one out (scores from different month models)
    allsess = [v for v in np.unique(sess) if (ben & (sess == v)).sum() >= 2 * MIN_N]
    for v in allsess:
        cal = {w: (np.where(ben & (sess == w))[0], np.array([], int)) for w in allsess if w != v}
        new = {v: (np.where(ben & (sess == v))[0], np.where(~ben & (sess == v))[0])}
        r = evaluate(s, cal, new, "session_all")
        res += r
    print(f"all months: {len(allsess)} sessions", flush=True)

json.dump(res, open(OUT / f"e5_group_{NAME}.json", "w"), indent=1)
# summary
import collections
agg = collections.defaultdict(list)
for x in res:
    agg[(x["unit"], x.get("K_requested", 0), x["alpha"], x["rule"])].append(x)
for (u, kr, a, r), L in sorted(agg.items()):
    fa = np.array([x["benign_alarm"] for x in L]); rc = [x["recall"] for x in L if x["recall"] is not None]
    print(f"{u:11s} Kreq={kr:2d} alpha={a:.2f} {r:12s} n={len(L):3d} K~{int(np.median([x['K'] for x in L])):3d} "
          f"FA mean {100*fa.mean():6.2f}  share>alpha {100*(fa > a).mean():5.1f}%  "
          f"share>2alpha {100*(fa > 2*a).mean():5.1f}%  recall {100*np.mean(rc) if rc else float('nan'):5.1f}")
print("done")
