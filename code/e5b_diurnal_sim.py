"""E5b (JISA revision): day/night cycles and temporal dependence, simulated where true rates are known.

Neither dataset contains a full daily cycle (CICIIoT2025 benign: one hour; Farm-Flow benign: daytime hours on
nine days), so the effect of cycles is simulated. One record every 5 minutes (288 per day). Benign latent
  x_t = c * sin(2 pi h_t / 24) + sqrt(1 - c^2) * z_t,   z_t Gaussian AR(1) with coefficient rho,
score s_t = F^{-1}(Phi(x_t)) with F the Beta(2, 20) distribution, so that the score is high at the daily peak.
Commissioning of 6 h, 1, 3, or 7 days starts at a random hour; 14 days of operation follow.
Thresholds compared:
  pooled    the conformal threshold on all commissioning records (the paper's rule)
  hourbin   one conformal threshold per 4-h bin of the day (Mondrian); a bin without enough commissioning
            records falls back to the pooled threshold
  aci       adaptive conformal inference (Gibbs and Candes 2021): level updated online,
            alpha_{t+1} = alpha_t + gamma (alpha - 1{s_t > q_t}), q_t the (1 - alpha_t) conformal quantile
            of the commissioning scores; every alarm is fed back as an error, because without labels an
            operator cannot tell benign alarms from attacks
Attack (second run): during operation days 5-7, 20% of records are attack records with scores Beta(4, 6)
(a low-and-slow attacker that overlaps benign traffic); recall during the attack and benign false-alarm rate
after it are measured.
Metrics: false-alarm rate over operation, worst 4-h bin, P(rate > alpha) over replicates.

usage: python e5b_diurnal_sim.py results"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as B, norm

OUT = Path(sys.argv[1])
ALPHA, GAMMA, REPS, C = 0.05, 0.005, 500, 0.6
PER_DAY, OPS_DAYS = 288, 14
COMM = {"6h": 72, "1d": 288, "3d": 864, "7d": 2016}
RHOS = [0.0, 0.9, 0.99]
NBIN = 6  # 4-h bins
rng = np.random.default_rng(0)
FB = B(2, 20)


def series(n, rho, start):
    z = np.empty((REPS, n))
    z[:, 0] = rng.standard_normal(REPS)
    e = rng.standard_normal((REPS, n)) * np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        z[:, i] = rho * z[:, i - 1] + e[:, i]
    h = (start[:, None] + np.arange(n)[None, :] * 24 / PER_DAY) % 24
    x = C * np.sin(2 * np.pi * h / 24) + np.sqrt(1 - C ** 2) * z
    return FB.ppf(norm.cdf(x)), (h // (24 / NBIN)).astype(int)


def conf_sorted(srt, a):
    """conformal threshold per row of sorted scores at levels a (array per row)"""
    n = srt.shape[1]
    j = np.ceil((n + 1) * (1 - a)).astype(int)
    q = np.full(len(srt), np.inf)
    ok = (j >= 1) & (j <= n)
    q[ok] = srt[np.where(ok)[0], j[ok] - 1]
    q[j < 1] = -np.inf
    return q


res = []
for rho in RHOS:
    for cname, nc in COMM.items():
        start = rng.uniform(0, 24, REPS)
        n_ops = OPS_DAYS * PER_DAY
        s, hb = series(nc + n_ops, rho, start)
        sc, bc, so, bo = s[:, :nc], hb[:, :nc], s[:, nc:], hb[:, nc:]
        srt = np.sort(sc, 1)
        q_pool = conf_sorted(srt, np.full(REPS, ALPHA))
        # Mondrian per 4-h bin
        q_bin = np.repeat(q_pool[:, None], NBIN, 1)
        n_missing = np.zeros(REPS)
        for r in range(REPS):
            for k in range(NBIN):
                v = np.sort(sc[r, bc[r] == k])
                j = int(np.ceil((len(v) + 1) * (1 - ALPHA)))
                if j <= len(v):
                    q_bin[r, k] = v[j - 1]
                else:
                    n_missing[r] += 1
        q_bin_t = np.take_along_axis(q_bin, bo, 1)

        def aci(stream, att=None):
            a = np.full(REPS, ALPHA)
            alarms = np.zeros_like(stream, bool)
            for i in range(stream.shape[1]):
                q = conf_sorted(srt, a)
                al = stream[:, i] > q
                alarms[:, i] = al
                a = a + GAMMA * (ALPHA - al)
            return alarms

        al = {"pooled": so > q_pool[:, None], "hourbin": so > q_bin_t, "aci": aci(so)}
        for meth, A in al.items():
            fa = A.mean(1)
            bins = np.stack([(A * (bo == k)).sum(1) / np.maximum((bo == k).sum(1), 1) for k in range(NBIN)], 1)
            res.append(dict(rho=rho, comm=cname, method=meth, run="benign",
                            fa=float(fa.mean()), p_fa_gt=float((fa > ALPHA).mean()),
                            p_fa_gt_1p5=float((fa > 1.5 * ALPHA).mean()),
                            worst_bin=float(bins.max(1).mean()), bins_missing=float(n_missing.mean()) if meth == "hourbin" else None))
        # attack run: days 5-7 of operation, 20% of records replaced by attack records
        w0, w1 = 5 * PER_DAY, 8 * PER_DAY
        is_att = np.zeros_like(so, bool)
        is_att[:, w0:w1] = rng.random((REPS, w1 - w0)) < 0.2
        sa = so.copy()
        sa[is_att] = B(4, 6).rvs(is_att.sum(), random_state=rng)
        A_aci = aci(sa)
        att_al = {"pooled": sa > q_pool[:, None], "hourbin": sa > q_bin_t, "aci": A_aci}
        post = np.zeros_like(so, bool)
        post[:, w1:] = True
        last = np.zeros_like(so, bool)
        last[:, w1 - PER_DAY:w1] = True
        for meth, A in att_al.items():
            rec = (A & is_att).sum(1) / is_att.sum(1)
            rec_last = (A & is_att & last).sum(1) / np.maximum((is_att & last).sum(1), 1)
            fa_post = (A & post).sum(1) / post.sum(1)
            res.append(dict(rho=rho, comm=cname, method=meth, run="attack",
                            recall=float(rec.mean()), recall_last_day=float(rec_last.mean()),
                            fa_after=float(fa_post.mean())))
        print(rho, cname, "done", flush=True)
json.dump(res, open(OUT / "e5b_diurnal_sim.json", "w"), indent=1)

print(f"{'rho':>5} {'comm':>4} {'method':>8} | {'FA%':>5} {'P>a':>5} {'P>1.5a':>6} {'worst4h%':>8} | "
      f"{'rec%':>5} {'recLastDay%':>11} {'FAafter%':>8}")
for rho in RHOS:
    for cname in COMM:
        for meth in ["pooled", "hourbin", "aci"]:
            b_ = next(r for r in res if r["rho"] == rho and r["comm"] == cname and r["method"] == meth and r["run"] == "benign")
            a_ = next(r for r in res if r["rho"] == rho and r["comm"] == cname and r["method"] == meth and r["run"] == "attack")
            print(f"{rho:>5} {cname:>4} {meth:>8} | {100*b_['fa']:5.1f} {100*b_['p_fa_gt']:5.0f} {100*b_['p_fa_gt_1p5']:6.0f} "
                  f"{100*b_['worst_bin']:8.1f} | {100*a_['recall']:5.1f} {100*a_['recall_last_day']:11.1f} {100*a_['fa_after']:8.1f}")
