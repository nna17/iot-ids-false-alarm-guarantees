"""E3b: ablation of the screen-remove-correct rule, coverage of the screening bound, and certified vs uncertified
operation. Same folds, splits, contamination, and classifier as e3_recal.py.

Components, all at the screening level tau* chosen on public benign validation data:
  remove          : drop screened records, conformal at alpha
  remove+level    : drop screened records, conformal at alpha' (record-level Clopper-Pearson pi_bar); no inflation
  remove+level+rank: as above plus ceil(alpha' eps_bar n_r) ranks (the proposed rule, Eq. 5)
  full            : proposed rule; when it abstains, removal at alpha is applied and flagged as not certified
  *_thin          : as above, with pi_bar computed on records thinned in time per entity (every l-th record, l the
                    smallest lag at which the autocorrelation of the screening indicator falls below 0.1)
Coverage: pi_bar >= pi_true, pi_true the screening rate of the added entities' later benign records (test half),
the quantity Proposition 2 bounds. Certified vs uncertified: false alarms and recall split by the abstention flag.

usage: python e3_ablation.py cache/ciciiot2025 results"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import beta
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS, SEED, SPLITS = int(os.environ.get("FOLDS", 5)), 0, 3
ALPHA, MIN_FAM, GAMMA = 0.05, 50, 0.05
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
GRID = [(0.0, 0.05), (0.02, 0.05), (0.05, 0.05), (0.10, 0.10), (0.20, 0.20), (0.10, 0.02), (0.20, 0.05)]
P = dict(num_leaves=63, learning_rate=0.05, min_child_samples=20, colsample_bytree=0.8, reg_lambda=1.0)

z = np.load(CACHE / "data.npz")
X, cat, dev, t = z["X"], z["label2"], z["device"], z["t"]
ent = z["entity"] if "entity" in z.files else dev
NAME = os.environ.get("NAME", CACHE.name)
X = np.sign(X) * np.log1p(np.abs(X))
classes = sorted(set(cat))
ben = cat == "benign"


def conformal(scores, a, extra=0):
    n = len(scores)
    j = int(np.ceil((n + 1) * (1 - a))) + extra
    return np.inf if j > n else float(np.sort(scores)[j - 1])


def train(tr):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(tr, groups=dev[tr]))
    a, b = tr[a], tr[b]
    labs = sorted(set(cat[a]))
    yi = {c: i for i, c in enumerate(labs)}
    ya = np.array([yi[c] for c in cat[a]])
    kb = np.isin(cat[b], labs)
    cnt = np.bincount(ya, minlength=len(labs)).astype(float)
    m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=8, **P)
    m.fit(X[a], ya, sample_weight=(len(ya) / (len(labs) * cnt))[ya],
          eval_set=[(X[b][kb], np.array([yi[c] for c in cat[b][kb]]))],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = yi["benign"]
    att_cols = [i for c, i in yi.items() if c != "benign"]
    vb = b[cat[b] == "benign"]
    pv = m.predict_proba(X[vb])[:, att_cols].max(1)
    tau_star = next((tt for tt in TAU_GRID if (pv >= tt).mean() <= ALPHA / 5), TAU_GRID[-1])

    def score_mark(idx):
        P_ = m.predict_proba(X[idx])
        return 1 - P_[:, bi], P_[:, att_cols].max(1)
    return score_mark, tau_star, vb


def cp_upper(k, n, g=GAMMA):
    return 1.0 if k >= n else float(beta.ppf(1 - g, k + 1, n - k))


def pi_record(marked, n_r, eps_bar):
    n_m = int(marked.sum())
    b_min = int(np.floor(n_r * (1 - eps_bar))) - n_m
    return 1.0 if b_min <= 0 else cp_upper(min(n_m, b_min), b_min)


def thin_lag(ind, ents_, max_lag=200):
    """smallest lag at which the pooled within-entity autocorrelation of the indicator falls below 0.1"""
    x = ind.astype(float)
    if x.std() == 0:
        return 1
    for lag in range(1, max_lag + 1):
        num, den = 0.0, 0.0
        mu = x.mean()
        for e in np.unique(ents_):
            v = x[ents_ == e] - mu
            if len(v) > lag:
                num += float((v[:-lag] * v[lag:]).sum())
                den += float((v * v).sum())
        if den == 0 or num / den < 0.1:
            return lag
    return max_lag


def pi_thinned(marked, ents_, lag, eps_bar):
    """record-level bound computed on every l-th record per entity (in time); records must be time-ordered per
    entity in the arrays passed. Hidden attacks are counted as in pi_record, on the thinned share."""
    keep = np.zeros(len(marked), bool)
    for e in np.unique(ents_):
        i = np.where(ents_ == e)[0]
        keep[i[::lag]] = True
    return pi_record(marked[keep], int(keep.sum()), eps_bar), lag


def rule(sR, mR, pi_bar, eps_bar, inflate=True):
    """threshold at level alpha' on unmarked records (+ inflation), or None (abstain)"""
    if pi_bar >= ALPHA:
        return None
    a2 = (ALPHA - pi_bar) / (1 - pi_bar)
    kept = np.sort(sR[~mR])
    n_u = len(kept)
    j = int(np.ceil((n_u + 1) * (1 - a2))) + (int(np.ceil(a2 * eps_bar * len(sR))) if inflate else 0)
    return None if j > n_u else float(kept[j - 1])


def halves(idx):
    f, s = [], []
    for d in np.unique(ent[idx]):
        i = idx[ent[idx] == d]
        i = i[np.argsort(t[i])]
        f += list(i[: len(i) // 2]); s += list(i[len(i) // 2:])
    return np.array(f, int), np.array(s, int)


res = []
rng = np.random.default_rng(SEED)
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    score_mark, tau, vb = train(tr)
    s_all, pm_all = np.full(len(X), np.nan), np.zeros(len(X))
    s_all[te], pm_all[te] = score_mark(te)
    # prospective screening-only level, chosen on public validation devices only (before the farm is seen):
    # recalibrate on the first half of each public device's benign records, test on the second half, and take
    # the largest level whose false-alarm rate stays at or below alpha
    s_all[vb], pm_all[vb] = score_mark(vb)
    rv, tv = halves(vb)
    a_pub = 0.02
    for a_ in np.arange(0.05, 0.0199, -0.0025):
        thr_ = conformal(s_all[rv][pm_all[rv] < tau], a_)
        if (s_all[tv] > thr_).mean() <= ALPHA:
            a_pub = float(a_); break
    print(f"fold {k}: alpha_pub {a_pub:.4f}", flush=True)
    farm_devs = np.unique(ent[te[ben[te]]])
    fams = [c for c in classes if c != "benign" and (cat[te] == c).sum() >= MIN_FAM]
    for sp in range(SPLITS):
        perm = rng.permutation(farm_devs)
        init, added = perm[: len(perm) // 2], perm[len(perm) // 2:]
        r_ben, test_ben = halves(te[ben[te] & np.isin(ent[te], added)])   # time-ordered per entity
        pi_true = float((pm_all[test_ben] >= tau).mean())
        # thinning lag from the screening indicator of the recalibration records (no labels needed in practice:
        # benign records dominate R; computed once per split)
        lag = thin_lag(pm_all[r_ben] >= tau, ent[r_ben].astype(str))
        for fam in fams:
            fam_idx = te[cat[te] == fam]
            for variant in ["random", "mimic", "worstcase"]:
                fi = rng.permutation(fam_idx)      # drawn for every variant, so splits match e3_recal.py
                if variant == "mimic":
                    continue
                pool, held = fi[: len(fi) // 2], fi[len(fi) // 2:]
                for eps, eps_bar in GRID:
                    n_ins = int(round(eps * len(r_ben) / (1 - eps)))
                    ins = pool[:n_ins]
                    if variant == "worstcase":
                        sR = np.concatenate([s_all[r_ben], np.zeros(n_ins)])
                        pR = np.concatenate([pm_all[r_ben], np.zeros(n_ins)])
                    else:
                        sR = s_all[np.concatenate([r_ben, ins])]
                        pR = pm_all[np.concatenate([r_ben, ins])]
                    # inserted records are appended to the entity sequences as a separate pseudo-entity
                    eR = np.concatenate([ent[r_ben].astype(str), np.full(len(sR) - len(r_ben), "__inserted__")])
                    mR = pR >= tau
                    n_r = len(sR)
                    pib = pi_record(mR, n_r, eps_bar)
                    pit, _ = pi_thinned(mR, eR, lag, eps_bar)
                    q_rem = conformal(sR[~mR], ALPHA)
                    out = {}
                    for tag, pb in [("", pib), ("_thin", pit)]:
                        q_l = rule(sR, mR, pb, eps_bar, inflate=False)
                        q_lr = rule(sR, mR, pb, eps_bar, inflate=True)
                        out["remove+level" + tag] = (q_rem if q_l is None else q_l, q_l is None)
                        out["remove+level+rank" + tag] = (q_rem if q_lr is None else q_lr, q_lr is None)
                    out["remove"] = (q_rem, False)
                    # prospective baselines: (a) level fixed on public data; (b) plug-in correction with the
                    # observed marked share instead of the Clopper-Pearson bound
                    out["remove_public"] = (conformal(sR[~mR], a_pub), False)
                    pi_hat = float(mR.mean())
                    q_pl = rule(sR, mR, pi_hat, eps_bar, inflate=True)
                    out["plugin"] = (q_rem if q_pl is None else q_pl, q_pl is None)
                    # screening-only at fixed stricter levels: matched-false-alarm comparison with the rule
                    for am in (0.030, 0.035, 0.040, 0.045):
                        out[f"remove_a{am}"] = (conformal(sR[~mR], am), False)
                    out["naive"] = (conformal(sR, ALPHA), False)
                    out["oracle"] = (conformal(s_all[r_ben], ALPHA), False)
                    for pol, (q, ab) in out.items():
                        res.append(dict(fold=k, split=sp, family=fam, variant=variant, eps=eps, eps_bar=eps_bar,
                                        policy=pol, abstain=bool(ab), tau_star=tau, n_r=n_r, marked=int(mR.sum()),
                                        pi_bar=pit if pol.endswith("_thin") else pib, pi_true=pi_true,
                                        lag=lag, benign_alarm=float((s_all[test_ben] > q).mean()),
                                        recall_family=float((s_all[held] > q).mean())))
        print(f"fold {k} split {sp}: tau* {tau}, pi_true {pi_true:.4f}, R {len(r_ben)}", flush=True)
    json.dump(res, open(OUT / f"e3_ablation_{NAME}.json", "w"))
print("done", len(res))
