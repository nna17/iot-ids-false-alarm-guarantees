"""E5d: simulation of the screened recalibration certificate (Propositions 2-3) under its assumptions and when they
fail (review 13).

Benign scores U(0,1), so a threshold q has true benign alarm rate 1 - q exactly. Screening marks a benign record
with probability p(s) = lam * s^8 (it prefers high scores, as a classifier does), so pi_b = lam / 9. The
recalibration set has N_b benign records and attacks: a share of the attacks is recognised and marked, the rest are
hidden among kept records at score 0, the worst case for the false-alarm bound. The rule computes pi_bar
(Clopper-Pearson on n_m marked out of n_min), alpha', the inflated rank j, and either certifies a threshold or
abstains. Reported over certified recalibrations: coverage P(pi_b <= pi_bar), mean true benign alarm rate (the
quantity Proposition 3 bounds by alpha on the coverage event), and the share of recalibrations above alpha.
Scenarios:
  assumptions hold   : hidden attacks r <= eps_bar n_r, independent screening of benign records
  r > eps_bar n_r    : more hidden attacks than the bound
  clustered marking  : benign records marked in bursts of 20 (dependent screening indicators)

usage: python e5d_sim_recal.py results"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as B

OUT = Path(sys.argv[1])
ALPHA, GAMMA, REPS = 0.05, 0.05, 5000
rng = np.random.default_rng(11)


def cp_upper(k, n):
    return 1.0 if k >= n else float(B.ppf(1 - GAMMA, k + 1, n - k))


def one(n_b, lam, eps_bar, n_hidden, n_marked_att, cluster, uniform_mark=False):
    s = rng.uniform(size=n_b)
    p = np.full(n_b, lam / 9) if uniform_mark else np.minimum(1.0, lam * s ** 8)
    if cluster > 1:   # bursts: one draw per block decides for the whole block (same marginal pi_b)
        nb = int(np.ceil(n_b / cluster))
        u = np.repeat(rng.uniform(size=nb), cluster)[:n_b]
        order = np.argsort(s)                      # keep the score dependence: high-score records marked first
        mark = np.zeros(n_b, bool)
        mark[order] = u < np.sort(p)               # dependent indicators with the same marginal probabilities
    else:
        mark = rng.uniform(size=n_b) < p
    k_b = int(mark.sum())
    n_r = n_b + n_hidden + n_marked_att
    n_m = k_b + n_marked_att
    kept = np.concatenate([s[~mark], np.zeros(n_hidden)])
    n_u = len(kept)
    n_min = int(np.floor(n_r * (1 - eps_bar))) - n_m
    pi_bar = 1.0 if n_min <= 0 else cp_upper(min(n_m, n_min), n_min)
    pi_b = lam / 9
    if pi_bar >= ALPHA:
        return None, pi_b <= pi_bar
    a2 = (ALPHA - pi_bar) / (1 - pi_bar)
    j = int(np.ceil((n_u + 1) * (1 - a2))) + int(np.ceil(a2 * eps_bar * n_r))
    if j > n_u:
        return None, pi_b <= pi_bar
    q = float(np.sort(kept)[j - 1])
    return 1.0 - q, pi_b <= pi_bar


res = []
for n_b in (500, 2000):
    for lam in (0.09, 0.18):                        # pi_b = 1%, 2%
        for eps_bar in (0.02, 0.05):
            for mark_mode in ("score", "uniform"):
                for scen in ("holds", "r=4eps_bar", "clustered"):
                    n_r_approx = n_b / (1 - eps_bar)
                    n_hidden = int(round(4 * eps_bar * n_r_approx)) if scen == "r=4eps_bar" else int(np.floor(eps_bar * n_b))
                    cl = 20 if scen == "clustered" else 1
                    rates, cover, cover_cert = [], [], []
                    for _ in range(REPS):
                        r, c = one(n_b, lam, eps_bar, n_hidden, 0, cl, uniform_mark=(mark_mode == "uniform"))
                        cover.append(c)
                        if r is not None:
                            rates.append(r); cover_cert.append(c)
                    rates = np.array(rates)
                    q = (lambda p_: float(np.quantile(rates, p_)) if len(rates) else None)
                    row = dict(n_b=n_b, pi_b=lam / 9, eps_bar=eps_bar, marking=mark_mode, scenario=scen,
                               coverage=float(np.mean(cover)), certified=len(rates) / REPS,
                               coverage_certified=float(np.mean(cover_cert)) if cover_cert else None,
                               mean_rate=float(rates.mean()) if len(rates) else None,
                               mean_rate_se=float(rates.std() / np.sqrt(len(rates))) if len(rates) else None,
                               rate_median=q(0.5), rate_p90=q(0.9), rate_p99=q(0.99),
                               rate_max=float(rates.max()) if len(rates) else None,
                               share_above_alpha=float((rates > ALPHA).mean()) if len(rates) else None)
                    res.append(row)
                    mr = "--" if row["mean_rate"] is None else f"{100 * row['mean_rate']:.2f}+-{200 * row['mean_rate_se']:.2f}"
                    print(f"n_b={n_b:5d} pi_b={100 * lam / 9:.0f}% eb={eps_bar:.2f} {mark_mode:7s} {scen:10s} cov "
                          f"{100 * row['coverage']:5.1f}% cert {100 * row['certified']:5.1f}% mean rate {mr}% "
                          f"share>a {100 * (row['share_above_alpha'] or 0):5.1f}%", flush=True)
json.dump(res, open(OUT / "e5d_sim_recal.json", "w"), indent=1)
print("done")
