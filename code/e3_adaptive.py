"""E3c (JISA review): adaptive attacker that knows the screening rule, and a self-training baseline.

Same folds, devices, splits, classifier, and screening level tau* as e3_ablation.py.
Contamination variants (attack records added to the recalibration traffic R of the added devices):
  random     : records drawn at random from the family's insertion pool (reference; as in E3)
  adaptive   : the attacker knows the classifier and tau*: it inserts only pool records that escape screening
               (max attack probability < tau*), the highest-scoring first, replayed cyclically if there are fewer
               than needed. This maximises the rise of the threshold among records that pass screening.
  bound      : synthetic inserted records that escape screening and have the maximum score 1: the largest possible
               rise of the threshold for a given number of unscreened records (upper bound on any attacker).
Policies: naive, remove (screening at tau*, conformal at alpha), remove_argmax (drop records whose predicted class
is an attack, conformal at alpha), proposed (remove + level + rank, removal fallback
when it abstains), plugin, oracle (clean R), and selftrain (INSOMNIA-style: pseudo-label R with the classifier,
continue boosting on R plus an equal-size sample of the training data, recalibrate on records the updated model
labels benign; detection and false alarms measured with the updated model).
Metrics: benign false-alarm rate on later records of the added devices; recall on the held half of the family;
recall_evasive on held records that escape screening (the traffic an adaptive attacker would send afterwards).

usage: python e3_adaptive.py cache/ciciiot2025 results   (env FOLDS, NAME, SPLITS, SELF=0/1)"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import beta
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS, SEED = int(os.environ.get("FOLDS", 5)), 0
SPLITS = int(os.environ.get("SPLITS", 3))
SELF = os.environ.get("SELF", "1") == "1"
NJ = int(os.environ.get("NJ", 10))
ALPHA, MIN_FAM, GAMMA = 0.05, 50, 0.05
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
GRID = [(0.0, 0.05), (0.02, 0.05), (0.05, 0.05), (0.10, 0.10), (0.20, 0.20), (0.10, 0.02), (0.20, 0.05)]
SELF_EPS = {0.0, 0.10, 0.20}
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
    m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=NJ, **P)
    m.fit(X[a], ya, sample_weight=(len(ya) / (len(labs) * cnt))[ya],
          eval_set=[(X[b][kb], np.array([yi[c] for c in cat[b][kb]]))],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = yi["benign"]
    att_cols = [i for c, i in yi.items() if c != "benign"]
    vb = b[cat[b] == "benign"]
    pv = m.predict_proba(X[vb])[:, att_cols].max(1)
    tau_star = next((tt for tt in TAU_GRID if (pv >= tt).mean() <= ALPHA / 5), TAU_GRID[-1])
    return m, a, ya, yi, bi, att_cols, tau_star, vb


def cp_upper(k, n, g=GAMMA):
    return 1.0 if k >= n else float(beta.ppf(1 - g, k + 1, n - k))


def pi_record(marked, n_r, eps_bar):
    n_m = int(marked.sum())
    b_min = int(np.floor(n_r * (1 - eps_bar))) - n_m
    return 1.0 if b_min <= 0 else cp_upper(min(n_m, b_min), b_min)


def rule(sR, mR, pi_bar, eps_bar):
    if pi_bar >= ALPHA:
        return None
    a2 = (ALPHA - pi_bar) / (1 - pi_bar)
    kept = np.sort(sR[~mR])
    n_u = len(kept)
    j = int(np.ceil((n_u + 1) * (1 - a2))) + int(np.ceil(a2 * eps_bar * len(sR)))
    return None if j > n_u else float(kept[j - 1])


def halves(idx):
    f, s = [], []
    for d in np.unique(ent[idx]):
        i = idx[ent[idx] == d]
        i = i[np.argsort(t[i])]
        f += list(i[: len(i) // 2]); s += list(i[len(i) // 2:])
    return np.array(f, int), np.array(s, int)


def selftrain(m, a, ya, bi, att_cols, XR, rng):
    """INSOMNIA-style update: pseudo-label R, continue boosting on R + an equal-size sample of training data"""
    yR = m.predict_proba(XR).argmax(1)
    keep_tr = rng.choice(len(a), size=min(len(a), len(XR)), replace=False)
    Xu = np.vstack([X[a][keep_tr], XR])
    yu = np.concatenate([ya[keep_tr], yR])
    m2 = lgb.LGBMClassifier(n_estimators=100, objective="multiclass", verbose=-1, n_jobs=NJ, **P)
    # classes absent from the update data keep their trees; LightGBM needs the full label set present
    missing = np.setdiff1d(np.arange(len(m.classes_)), np.unique(yu))
    if len(missing):
        Xu = np.vstack([Xu, X[a][[np.where(ya == c)[0][0] for c in missing]]])
        yu = np.concatenate([yu, missing])
    m2.fit(Xu, yu, init_model=m.booster_)

    def sc(Xq):
        P_ = m2.predict_proba(Xq)
        return 1 - P_[:, bi], P_.argmax(1) == bi
    sRn, benR = sc(XR)
    return conformal(sRn[benR], ALPHA), sc


res = []
rng = np.random.default_rng(SEED)
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    m, a, ya, yi, bi, att_cols, tau, vb = train(tr)
    s_all, pm_all = np.full(len(X), np.nan), np.zeros(len(X))
    P_ = m.predict_proba(X[te])
    s_all[te], pm_all[te] = 1 - P_[:, bi], P_[:, att_cols].max(1)
    ab_all = np.zeros(len(X), bool)
    ab_all[te] = P_.argmax(1) != bi
    farm_devs = np.unique(ent[te[ben[te]]])
    fams = [c for c in classes if c != "benign" and (cat[te] == c).sum() >= MIN_FAM]
    for sp in range(SPLITS):
        perm = rng.permutation(farm_devs)
        init, added = perm[: len(perm) // 2], perm[len(perm) // 2:]
        r_ben, test_ben = halves(te[ben[te] & np.isin(ent[te], added)])
        for fam in fams:
            fam_idx = te[cat[te] == fam]
            fi = rng.permutation(fam_idx)
            pool, held = fi[: len(fi) // 2], fi[len(fi) // 2:]
            esc_pool = pool[pm_all[pool] < tau]
            esc_pool = esc_pool[np.argsort(-s_all[esc_pool])]
            held_ev = held[pm_all[held] < tau]
            for variant in ["random", "adaptive", "bound"]:
                if variant == "adaptive" and len(esc_pool) == 0:
                    continue
                for eps, eps_bar in GRID:
                    n_ins = int(round(eps * len(r_ben) / (1 - eps)))
                    if variant == "random":
                        ins = pool[:n_ins]
                    elif variant == "adaptive":
                        ins = esc_pool[np.arange(n_ins) % len(esc_pool)]
                    if variant == "bound":
                        sR = np.concatenate([s_all[r_ben], np.ones(n_ins)])
                        pR = np.concatenate([pm_all[r_ben], np.zeros(n_ins)])
                        aR = np.concatenate([ab_all[r_ben], np.zeros(n_ins, bool)])
                    else:
                        sR = s_all[np.concatenate([r_ben, ins])]
                        pR = pm_all[np.concatenate([r_ben, ins])]
                        aR = ab_all[np.concatenate([r_ben, ins])]
                    mR = pR >= tau
                    q_rem = conformal(sR[~mR], ALPHA)
                    q_pr = rule(sR, mR, pi_record(mR, len(sR), eps_bar), eps_bar)
                    q_pl = rule(sR, mR, float(mR.mean()), eps_bar)
                    out = {"naive": (conformal(sR, ALPHA), False), "remove": (q_rem, False), "remove_argmax": (conformal(sR[~aR], ALPHA), False),
                           "proposed": (q_rem if q_pr is None else q_pr, q_pr is None),
                           "plugin": (q_rem if q_pl is None else q_pl, q_pl is None),
                           "oracle": (conformal(s_all[r_ben], ALPHA), False)}
                    base = dict(fold=k, split=sp, family=fam, variant=variant, eps=eps, eps_bar=eps_bar,
                                tau_star=tau, n_r=len(sR), n_ins=n_ins, n_esc_pool=len(esc_pool),
                                marked=int(mR.sum()), held_ev=len(held_ev))
                    for pol, (q, ab) in out.items():
                        res.append(dict(base, policy=pol, abstain=bool(ab),
                                        benign_alarm=float((s_all[test_ben] > q).mean()),
                                        recall_family=float((s_all[held] > q).mean()),
                                        recall_evasive=float((s_all[held_ev] > q).mean()) if len(held_ev) else None))
                    if SELF and variant != "bound" and eps in SELF_EPS and eps_bar == max(eps, 0.05):
                        XR = X[np.concatenate([r_ben, ins])]
                        q_st, sc = selftrain(m, a, ya, bi, att_cols, XR, rng)
                        sb, _ = sc(X[test_ben]); sh, _ = sc(X[held])
                        se = sc(X[held_ev])[0] if len(held_ev) else None
                        res.append(dict(base, policy="selftrain", abstain=False,
                                        benign_alarm=float((sb > q_st).mean()),
                                        recall_family=float((sh > q_st).mean()),
                                        recall_evasive=float((se > q_st).mean()) if se is not None else None))
        print(f"fold {k} split {sp}: tau* {tau}, R {len(r_ben)}, families {len(fams)}", flush=True)
    json.dump(res, open(OUT / f"e3_adaptive_{NAME}.json", "w"))
print("done", len(res))
