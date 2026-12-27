"""E3a: recalibration after a declared change, under attack contamination (CICIIoT2025, device-disjoint folds).

Per outer fold the held-out device group is 'the farm'; the classifier f is trained on the other devices.
The farm's devices are split at random into 'initial' and 'added' (new devices = declared change).
  commissioning : first half (by time) of the initial devices' benign records -> static threshold q0
  recalibration : first half of the added devices' benign records (R_benign), plus inserted attack records of one
                  family at share eps of R ('random' records, or 'mimic' = the family's lowest-scoring records,
                  an attacker imitating benign traffic)
  test          : second half of the added devices' benign records (false alarms); the family's records not
                  used for contamination, and all other families' records (recall)
Policies (Section 5.3): static, naive, rolling quantile, removal of screened records, +inf marking,
proposed (+inf and rank inflated by ceil(eps_bar n_r); abstain if j > unmarked -> keep q0, not certified),
oracle (conformal on R_benign only, clean reference).
Score: classifier benign deficit s = 1 - p_benign (chosen in E2). Screening: f names an attack with p >= TAU.

usage: python e3_recal.py cache/ciciiot2025 results"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import beta
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS, SEED, SPLITS = int(__import__('os').environ.get('FOLDS', 5)), 0, 3                   # outer folds; random initial/added device splits per fold
ALPHA, TAU, MIN_FAM, GAMMA = 0.05, 0.5, 50, 0.05
TAUS = [0.5, 0.9, 0.99]
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
GRID = [(0.0, 0.05), (0.02, 0.05), (0.05, 0.05), (0.10, 0.10), (0.20, 0.20), (0.10, 0.02), (0.20, 0.05)]
P = dict(num_leaves=63, learning_rate=0.05, min_child_samples=20, colsample_bytree=0.8, reg_lambda=1.0)

z = np.load(CACHE / "data.npz")
X, cat, dev, t = z["X"], z["label2"], z["device"], z["t"]
ent = z["entity"] if "entity" in z.files else dev        # entity = device (CICIIoT2025) or host (Farm-Flow)
NAME = __import__("os").environ.get("NAME", CACHE.name)
X = np.sign(X) * np.log1p(np.abs(X))
classes = sorted(set(cat))
ben = cat == "benign"


def conformal(scores, a, extra=0):
    """j-th smallest score with j = ceil((n+1)(1-a)) + extra; +inf when j exceeds the number of scores."""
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
    # tau chosen on public benign validation data: smallest tau marking at most alpha/5 of benign records
    tau_star = next((tt for tt in TAU_GRID if (pv >= tt).mean() <= ALPHA / 5), TAU_GRID[-1])
    def score_mark(idx):
        P_ = m.predict_proba(X[idx])
        return 1 - P_[:, bi], P_[:, att_cols].max(1)       # score; largest attack-class probability
    return score_mark, tau_star


def cp_upper(k, n, g=GAMMA):
    """one-sided Clopper-Pearson upper confidence bound for a proportion k/n at level 1-g"""
    return 1.0 if k >= n else float(beta.ppf(1 - g, k + 1, n - k))


def screen_remove(sR, pR, tau, eps_bar, pi_bar=None):
    """Screen-remove-correct rule: drop records the classifier names as an attack with probability >= tau,
    calibrate the rest at alpha' = (alpha - pi_bar)/(1 - pi_bar), pi_bar an upper bound on the share of benign
    records that screening marks (default: Clopper-Pearson bound on the marked share of R), and add
    ceil(alpha' eps_bar n_r) ranks for hidden attacks among the kept records. Returns (threshold or None, pi_bar)."""
    marked = pR >= tau
    if pi_bar is None:
        n_m = int(marked.sum())
        b_min = int(np.floor(len(sR) * (1 - eps_bar))) - n_m
        pi_bar = 1.0 if b_min <= 0 else cp_upper(min(n_m, b_min), b_min)
    if pi_bar >= ALPHA:
        return None, pi_bar
    a2 = (ALPHA - pi_bar) / (1 - pi_bar)
    kept = np.sort(sR[~marked])
    n_u = len(kept)
    j = int(np.ceil((n_u + 1) * (1 - a2))) + int(np.ceil(a2 * eps_bar * len(sR)))
    return (None if j > n_u else float(kept[j - 1])), pi_bar


def halves(idx):
    """first and second half by time, per device"""
    f, s = [], []
    for d in np.unique(ent[idx]):
        i = idx[ent[idx] == d]
        i = i[np.argsort(t[i])]
        f += list(i[: len(i) // 2]); s += list(i[len(i) // 2:])
    return np.array(f, int), np.array(s, int)


res = []
rng = np.random.default_rng(SEED)
for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, cat, dev)):
    score_mark, tau_star = train(tr)
    print(f"fold {k}: tau* = {tau_star}", flush=True)
    s_all, pm_all = np.full(len(X), np.nan), np.zeros(len(X))
    s_all[te], pm_all[te] = score_mark(te)
    mk_all = pm_all >= TAU
    farm_devs = np.unique(ent[te[ben[te]]])
    fams = [c for c in classes if c != "benign" and (cat[te] == c).sum() >= MIN_FAM]
    for sp in range(SPLITS):
        perm = rng.permutation(farm_devs)
        init, added = perm[: len(perm) // 2], perm[len(perm) // 2:]
        comm, _ = halves(te[ben[te] & np.isin(ent[te], init)])
        r_ben, test_ben = halves(te[ben[te] & np.isin(ent[te], added)])
        q0 = conformal(s_all[comm], ALPHA)
        for fam in fams:
            fam_idx = te[cat[te] == fam]
            for variant in ["random", "mimic", "worstcase"]:
                fi = rng.permutation(fam_idx)
                pool, held = fi[: len(fi) // 2], fi[len(fi) // 2:]
                if variant == "mimic":                       # attacker chooses the most benign-looking records
                    pool = pool[np.argsort(s_all[pool])]
                for eps, eps_bar in GRID:
                    n_ins = int(round(eps * len(r_ben) / (1 - eps)))
                    ins = pool[:n_ins]
                    if variant == "worstcase":
                        # theoretical worst case for validity: hidden attack records score like the most benign
                        # traffic (score 0) and escape screening
                        sR = np.concatenate([s_all[r_ben], np.zeros(n_ins)])
                        pR = np.concatenate([pm_all[r_ben], np.zeros(n_ins)])
                    else:
                        sR = s_all[np.concatenate([r_ben, ins])]
                        pR = pm_all[np.concatenate([r_ben, ins])]
                    mR = pR >= TAU
                    n_r, u = len(sR), int((~mR).sum())
                    m_inf = np.where(mR, np.inf, sR)
                    # corrected inflation: r hidden records also raise n_r, so the threshold moves down by about
                    # alpha*r ranks, not r: m = ceil(alpha*eps_bar*n_r) (Proposition 1); the loose rule is kept
                    extra = int(np.ceil(ALPHA * eps_bar * n_r))
                    extra_loose = int(np.ceil(eps_bar * n_r))
                    j = int(np.ceil((n_r + 1) * (1 - ALPHA))) + extra
                    abstain = j > u
                    abstain_nm = j > n_r
                    abstain_loose = j - extra + extra_loose > u
                    q_or = conformal(s_all[r_ben], ALPHA)
                    thr = {"static": q0,
                           "naive": conformal(sR, ALPHA),
                           "rolling": float(np.quantile(sR, 1 - ALPHA)),
                           "removal": conformal(sR[~mR], ALPHA),
                           "inf_mark": conformal(m_inf, ALPHA),
                           "proposed": q0 if abstain else conformal(m_inf, ALPHA, extra),
                           "inflated_nomark": q0 if abstain_nm else conformal(sR, ALPHA, extra),
                           "proposed_loose": q0 if abstain_loose else conformal(m_inf, ALPHA, extra_loose),
                           "oracle": q_or}
                    abst = {"proposed": abstain, "inflated_nomark": abstain_nm, "proposed_loose": abstain_loose}
                    q, pi = screen_remove(sR, pR, tau_star, eps_bar)
                    thr["srm_final"] = conformal(sR[pR < tau_star], ALPHA) if q is None else q
                    abst["srm_final"] = q is None
                    pis = {}
                    for tau in TAUS:
                        q, pi = screen_remove(sR, pR, tau, eps_bar)
                        thr[f"srm_t{tau}"] = q0 if q is None else q
                        abst[f"srm_t{tau}"], pis[f"srm_t{tau}"] = q is None, pi
                        # reference: true benign marking rate of R's benign records (not available in practice)
                        q, pi = screen_remove(sR, pR, tau, eps_bar, pi_bar=float((pm_all[r_ben] >= tau).mean()))
                        thr[f"srm_t{tau}_truepi"] = q0 if q is None else q
                        abst[f"srm_t{tau}_truepi"], pis[f"srm_t{tau}_truepi"] = q is None, pi
                    others = te[~ben[te] & (cat[te] != fam)]
                    # share of inserted records that score at or below the clean threshold: only these can lower it
                    below = float((sR[len(r_ben):] <= q_or).mean()) if n_ins else None
                    for pol, q in thr.items():
                        res.append(dict(fold=k, split=sp, family=fam, variant=variant, eps=eps, eps_bar=eps_bar,
                                        eps_actual=n_ins / n_r, policy=pol, threshold=q, inserted_below_clean=below,
                                        abstain=bool(abst[pol]) if pol in abst else None, pi_bar=pis.get(pol),
                                        tau_star=tau_star,
                                        marked=int(mR.sum()), n_r=n_r,
                                        benign_alarm=float((s_all[test_ben] > q).mean()),
                                        recall_family=float((s_all[held] > q).mean()),
                                        recall_others=float((s_all[others] > q).mean()),
                                        static_benign_alarm=float((s_all[test_ben] > q0).mean())))
        print(f"fold {k} split {sp}: {len(fams)} families, comm {len(comm)}, R_benign {len(r_ben)}, "
              f"test benign {len(test_ben)}, static alarm on added devices "
              f"{(s_all[test_ben] > q0).mean():.4f}", flush=True)
    json.dump(res, open(OUT / f"e3_recal_{NAME}.json", "w"))
print("done", len(res))
