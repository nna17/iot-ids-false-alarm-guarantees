"""E6 (JISA revision): can an operator detect the silent degradation caused by poisoning, without labels?

Same folds, devices, splits, classifier, screening level, attackers, and recalibration rules as e3_adaptive.py
(E3c), without the self-training baseline. For every recalibration it records three label-free signals:
  threshold   : the recalibrated threshold q and the commissioning threshold q0 of the initial devices
  marked      : share of recalibration records marked by screening
  canaries    : alarm rate, under q and under q0, of labelled attack records from the public training data
                (the validation part of the training fold: never seen by the farm, known to the operator),
                all of them and those that escape screening (max attack probability < tau*)
plus the detection metrics of E3c, so that the signals can be compared with the actual loss of detection.

usage: python e6_degradation.py cache/ciciiot2025 results   (env FOLDS, NAME, SPLITS, NJ, NCAN)"""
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
NJ = int(os.environ.get("NJ", 10))
NCAN = int(os.environ.get("NCAN", 2000))
NPUB = int(os.environ.get("NPUB", 50))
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
    m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=NJ, **P)
    m.fit(X[a], ya, sample_weight=(len(ya) / (len(labs) * cnt))[ya],
          eval_set=[(X[b][kb], np.array([yi[c] for c in cat[b][kb]]))],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = yi["benign"]
    att_cols = [i for c, i in yi.items() if c != "benign"]
    vb = b[cat[b] == "benign"]
    pv = m.predict_proba(X[vb])[:, att_cols].max(1)
    tau_star = next((tt for tt in TAU_GRID if (pv >= tt).mean() <= ALPHA / 5), TAU_GRID[-1])
    return m, b, bi, att_cols, tau_star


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


def rate(s, q):
    return float((s > q).mean()) if len(s) else None


res, pub = [], []
rng = np.random.default_rng(SEED)
rng_pub = np.random.default_rng(SEED + 1)  # separate stream: farm draws stay as in the first E6 run
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    m, b, bi, att_cols, tau = train(tr)
    s_all, pm_all = np.full(len(X), np.nan), np.zeros(len(X))
    P_ = m.predict_proba(X[te])
    s_all[te], pm_all[te] = 1 - P_[:, bi], P_[:, att_cols].max(1)
    ab_all = np.zeros(len(X), bool)
    ab_all[te] = P_.argmax(1) != bi
    # canaries: labelled attack records of the public training data, not used to fit the trees
    can = b[cat[b] != "benign"]
    can = rng.choice(can, size=min(NCAN, len(can)), replace=False)
    Pc = m.predict_proba(X[can])
    s_can, pm_can = 1 - Pc[:, bi], Pc[:, att_cols].max(1)
    s_can_esc = s_can[pm_can < tau]
    # cut-off set on public data only: clean recalibrations simulated on the benign devices of the validation part
    # b of the training fold (never the farm's devices), with the same split into initial and added devices
    bb = b[ben[b]]
    Pb = m.predict_proba(X[bb])
    s_all[bb], pm_all[bb] = 1 - Pb[:, bi], Pb[:, att_cols].max(1)
    pub_devs = np.unique(ent[bb])
    if len(pub_devs) >= 2:
        for rp in range(NPUB):
            pp = rng_pub.permutation(pub_devs)
            ini, add = pp[: len(pp) // 2], pp[len(pp) // 2:]
            c0p, _ = halves(bb[np.isin(ent[bb], ini)])
            rbp, _ = halves(bb[np.isin(ent[bb], add)])
            if len(c0p) < 20 or len(rbp) < 20:
                continue
            q0p = conformal(s_all[c0p], ALPHA)
            sRp, mRp = s_all[rbp], pm_all[rbp] >= tau
            qp = rule(sRp, mRp, pi_record(mRp, len(sRp), 0.05), 0.05)
            qp = conformal(sRp[~mRp], ALPHA) if qp is None else qp
            pub.append(dict(fold=k, rep=rp, q0=q0p, q=qp, marked_share=float(mRp.mean()),
                            can0=rate(s_can, q0p), can=rate(s_can, qp),
                            can_esc0=rate(s_can_esc, q0p), can_esc=rate(s_can_esc, qp)))
    farm_devs = np.unique(ent[te[ben[te]]])
    fams = [c for c in classes if c != "benign" and (cat[te] == c).sum() >= MIN_FAM]
    for sp in range(SPLITS):
        perm = rng.permutation(farm_devs)
        init, added = perm[: len(perm) // 2], perm[len(perm) // 2:]
        c0, _ = halves(te[ben[te] & np.isin(ent[te], init)])
        q0 = conformal(s_all[c0], ALPHA)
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
                    out = {"naive": (conformal(sR, ALPHA), False), "remove": (q_rem, False),
                           "remove_argmax": (conformal(sR[~aR], ALPHA), False),
                           "proposed": (q_rem if q_pr is None else q_pr, q_pr is None),
                           "oracle": (conformal(s_all[r_ben], ALPHA), False)}
                    base = dict(fold=k, split=sp, family=fam, variant=variant, eps=eps, eps_bar=eps_bar,
                                tau_star=tau, n_r=len(sR), n_ins=n_ins, marked_share=float(mR.mean()),
                                q0=q0, n_can=len(s_can), n_can_esc=len(s_can_esc),
                                can0=rate(s_can, q0), can_esc0=rate(s_can_esc, q0),
                                fa0_init=rate(s_all[c0], q0))
                    for pol, (q, ab) in out.items():
                        res.append(dict(base, policy=pol, abstain=bool(ab), q=q,
                                        can=rate(s_can, q), can_esc=rate(s_can_esc, q),
                                        benign_alarm=rate(s_all[test_ben], q),
                                        recall_family=rate(s_all[held], q),
                                        recall_evasive=rate(s_all[held_ev], q)))
        print(f"fold {k} split {sp}: tau* {tau}, R {len(r_ben)}, canaries {len(s_can)}/{len(s_can_esc)} esc, "
              f"families {len(fams)}", flush=True)
    json.dump(res, open(OUT / f"e6_degradation_{NAME}.json", "w"))
    json.dump(pub, open(OUT / f"e6_public_{NAME}.json", "w"))
print("done", len(res))
