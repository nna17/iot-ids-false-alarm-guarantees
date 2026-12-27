"""E5c stress test: device-level rule with temporally correlated records within a device (assumption violated).

Same population as e5c_simulation.py (benign Beta(a,b), a~U(1,3), b~U(5,40)); records of a device follow a Gaussian
AR(1) process with coefficient phi, mapped to the device's Beta marginal, so each record still has the correct
marginal distribution and the true alarm rate is exact, but records are dependent. phi = 0 is the independent case.

usage: python e5c_corr.py results"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as Beta, binom, norm

OUT = Path(sys.argv[1])
REPS = 1000
rng = np.random.default_rng(13)
ALPHA, ETA = 0.05, 0.05


def tol_rank(m, a, eta):
    ks = np.arange(1, m + 1)
    ok = binom.cdf(ks - 1, m, 1 - a) >= 1 - eta
    return int(ks[ok][0]) if ok.any() else None


def order_stat(v, be):
    K = v.shape[-1]; r = int(np.ceil((K + 1) * (1 - be) - 1e-9))
    return np.full(v.shape[:-1], np.inf) if r > K else np.sort(v, axis=-1)[..., r - 1]


res = []
for phi in (0.0, 0.5, 0.9, 0.99):
    for K in (9, 15, 30):
        for m in (100, 300):
            a_ = rng.uniform(1, 3, (REPS, K + 1)); b_ = rng.uniform(5, 40, (REPS, K + 1))
            e = rng.normal(size=(REPS, K + 1, m))
            z = np.empty_like(e); z[..., 0] = e[..., 0]
            for t in range(1, m):
                z[..., t] = phi * z[..., t - 1] + np.sqrt(1 - phi ** 2) * e[..., t]
            x = Beta.ppf(norm.cdf(z), a_[..., None], b_[..., None])
            cal = np.sort(x[:, :K, :], axis=-1)
            k = tol_rank(m, ALPHA, ETA)
            u = cal[..., k - 1]
            for be in (0.1, 0.2):
                q = order_stat(u, be)
                R = np.where(np.isfinite(q), Beta.sf(np.clip(q, 0, 1), a_[:, K], b_[:, K]), 0.0)
                v = float((R > ALPHA).mean())
                lo, hi = binom.ppf([0.025, 0.975], REPS, v) / REPS if 0 < v < 1 else (v, v)
                res.append(dict(phi=phi, K=K, m=m, beta=be, eta=ETA, violation=v, ci_hi=float(hi),
                                bound=be + ETA, infinite=float((~np.isfinite(q)).mean())))
                print(f"phi={phi:4.2f} K={K:2d} m={m:4d} beta={be:.1f} violation {100*v:5.1f}% "
                      f"(bound {100*(be+ETA):.0f}%)", flush=True)
json.dump(res, open(OUT / "e5c_corr.json", "w"), indent=1)
print("done")
