"""E5c: simulation of the two-level device rule on independently generated device populations (review 12).

Each device has benign scores Beta(a, b) with a ~ U(1, 3) and b ~ U(5, 40) (heterogeneous devices, some noisy),
and attack scores Beta(6, 3). True alarm rates and recalls are computed exactly from the Beta survival function,
so violations of the bound are measured without estimation error. Optional ties: scores rounded to 0.01.
Per replicate, K calibration devices with m records each and one new device are drawn; rules:
  pooled      : conformal threshold at alpha on all calibration records
  tuned       : largest pooled level (grid) at which at most beta of the calibration devices exceed alpha in-sample
  group       : order statistic of per-device conformal thresholds (expectation-level statement)
  tol         : two-level rule (Proposition 1), bound beta + eta
Reported: P(true rate of the new device > alpha), mean recall, share of infinite thresholds.

usage: python e5c_simulation.py results"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as Beta, binom

OUT = Path(sys.argv[1])
REPS = 2000
rng = np.random.default_rng(7)
KS, MS = (5, 9, 15, 30, 60), (50, 100, 300, 1000)
CASES = [(0.05, 0.1, 0.05), (0.05, 0.2, 0.05), (0.01, 0.1, 0.05), (0.01, 0.2, 0.05)]
ATT = (6.0, 3.0)
R_MIN = 0.8
rng_gate = np.random.default_rng(99)   # separate stream: earlier results reproduce exactly


def conformal_sorted(xs, a):
    n = xs.shape[-1]; j = int(np.ceil((n + 1) * (1 - a)))
    return np.full(xs.shape[:-1], np.inf) if j > n else xs[..., j - 1]


def tol_rank(m, a, eta):
    ks = np.arange(1, m + 1)
    ok = binom.cdf(ks - 1, m, 1 - a) >= 1 - eta
    return int(ks[ok][0]) if ok.any() else None


def order_stat(v, be):
    K = v.shape[-1]; r = int(np.ceil((K + 1) * (1 - be) - 1e-9))
    return np.full(v.shape[:-1], np.inf) if r > K else np.sort(v, axis=-1)[..., r - 1]


def sf(q, a, b, ties):
    """true P(score > q) for Beta(a, b), scores optionally rounded to 0.01 (ties)"""
    q = np.asarray(q, float)
    if ties:   # rounded score r = round(x, 2) > q  <=>  x >= (floor(q*100)+0.5)/100 (for q not infinite)
        cut = (np.floor(q * 100 + 1e-12) + 0.5) / 100
        return np.where(np.isfinite(q), Beta.sf(np.clip(cut, 0, 1), a, b), 0.0)
    return np.where(np.isfinite(q), Beta.sf(np.clip(q, 0, 1), a, b), 0.0)


res = []
for ties in (False, True):
    for K in KS:
        for m in MS:
            a_ = rng.uniform(1, 3, (REPS, K + 1)); b_ = rng.uniform(5, 40, (REPS, K + 1))
            x = rng.beta(a_[..., None], b_[..., None], size=(REPS, K + 1, m))
            if ties:
                x = np.round(x, 2)
            cal = np.sort(x[:, :K, :], axis=-1)
            pooled = np.sort(cal.reshape(REPS, -1), axis=-1)
            an, bn = a_[:, K], b_[:, K]
            for alpha, be, eta in CASES:
                k = tol_rank(m, alpha, eta)
                u = cal[..., k - 1] if k is not None else np.full((REPS, K), np.inf)
                q_tol = order_stat(u, be)
                q_grp = order_stat(conformal_sorted(cal, alpha), be)
                q_pool = conformal_sorted(pooled, alpha)
                # tuned pooled: largest grid level with in-sample share of calibration devices above alpha <= beta
                q_tuned = conformal_sorted(pooled, 0.0005)
                done = np.zeros(REPS, bool)
                for a2 in np.round(np.arange(alpha, 0.0004, -alpha / 20), 6):
                    q2 = conformal_sorted(pooled, a2)
                    share = ((cal > q2[:, None, None]).mean(axis=-1) > alpha).mean(axis=-1)
                    ok = (share <= be) & ~done
                    q_tuned = np.where(ok, q2, q_tuned); done |= ok
                # feasibility gate: recall on 200 labelled public attack records must reach R_MIN
                att = rng_gate.beta(ATT[0], ATT[1], size=(REPS, 200))
                if ties:
                    att = np.round(att, 2)
                for rule, q in (("pooled", q_pool), ("tuned", q_tuned), ("group", q_grp), ("tol", q_tol)):
                    R = sf(q, an, bn, ties)
                    rec = sf(q, ATT[0], ATT[1], ties)
                    passed = (att > q[:, None]).mean(axis=1) >= R_MIN
                    res.append(dict(ties=ties, K=K, m=m, alpha=alpha, beta=be, eta=eta, rule=rule,
                                    violation=float((R > alpha).mean()), recall=float(rec.mean()),
                                    infinite=float((~np.isfinite(q)).mean()), bound=be + eta,
                                    gate_pass=float(passed.mean()),
                                    violation_given_pass=float((R[passed] > alpha).mean()) if passed.any() else None,
                                    n_pass=int(passed.sum())))
            print(f"ties={ties} K={K} m={m} done", flush=True)
json.dump(res, open(OUT / "e5c_simulation.json", "w"), indent=1)

print("\nties   K    m   alpha beta | violation: pooled tuned group tol (bound) | recall tol/tuned | inf tol")
for x in res:
    pass
for ties in (False, True):
    for alpha, be, eta in CASES:
        for K in KS:
            for m in MS:
                g = {x["rule"]: x for x in res if x["ties"] == ties and x["K"] == K and x["m"] == m
                     and x["alpha"] == alpha and x["beta"] == be}
                print(f"{str(ties):5s} {K:3d} {m:5d}  {alpha:.2f} {be:.1f} | {100*g['pooled']['violation']:5.1f} "
                      f"{100*g['tuned']['violation']:5.1f} {100*g['group']['violation']:5.1f} "
                      f"{100*g['tol']['violation']:5.1f} ({100*(be+eta):.0f}) | {100*g['tol']['recall']:5.1f} "
                      f"{100*g['tuned']['recall']:5.1f} | {100*g['tol']['infinite']:5.1f}")
print("done")
