"""E3b: change monitor (Section 5.3). Online randomised conformal p-values (Eq. online) and a conformal test
martingale with betting factor g(p) = mean_kappa [k/2 p^(k-1) + k/2 (1-p)^(k-1)], kappa in 0.1..0.9; a change is
declared when the capital reaches 1/DELTA. Compared with repeated two-sample KS tests (all scores and below-threshold
scores) and a two-sided CUSUM.

Null (no change; the anytime guarantee concerns P(any false trigger over the whole period)):
  iid      : independent N(0,1) window values
  ar05/ar09: AR(1) values with phi 0.5 / 0.9 (temporally correlated), standardised
  real     : median score per entity window of real benign traffic (classifier trained on other device groups)
Changes (detection delay, in windows after the change):
  synthetic sudden shift +0.5 / +1 / -1 sd, gradual ramp to +1 sd over 1,440 windows
  real: a device's benign windows followed by its own attack windows

usage: python e3_monitor.py cache/ciciiot2025 results [window_ms]"""
import bisect
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WIN_MS = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000
DELTA, KAPPAS = 0.01, np.arange(0.1, 1.0, 0.1)
N_COMM, N_OP, REPS = 360, 10_080, int(__import__("os").environ.get("REPS", 200))         # synthetic: commissioning windows; one week of 1-min windows
KS_EVERY, KS_LEN, KS_A = 60, 60, 0.01
rng = np.random.default_rng(0)


def g(p):
    return np.mean(0.5 * KAPPAS * p ** (KAPPAS - 1) + 0.5 * KAPPAS * (1 - p) ** (KAPPAS - 1))


def online_p(z, n_comm):
    """online randomised conformal p-values (Eq. online) of the operation values, against all earlier values since
    calibration, commissioning first; small p = value larger than earlier ones"""
    ref = sorted(z[:n_comm])
    for v in z[n_comm:]:
        lo, hi = bisect.bisect_left(ref, v), bisect.bisect_right(ref, v)
        p = ((len(ref) - hi) + rng.uniform() * (hi - lo + 1)) / (len(ref) + 1)
        bisect.insort(ref, v)
        yield min(max(p, 1e-12), 1 - 1e-12)


def martingale_power(z, n_comm):
    """mixture of two-sided power betting functions g(p); first trigger index or None"""
    logm, thr = 0.0, np.log(1 / DELTA)
    for i, p in enumerate(online_p(z, n_comm)):
        logm += np.log(g(p))
        if logm >= thr:
            return i
    return None


def martingale_jumper(z, n_comm, J=0.01):
    """Simple Jumper (Vovk et al. 2021): capital in three betting states eps in {-1,0,1} with factors
    1 + eps (p - 1/2), each averaging 1 over a uniform p; a share J of the capital is redistributed equally
    before each bet, so the bet can switch direction after a change. Valid test martingale."""
    eps = np.array([-1.0, 0.0, 1.0])
    c = np.full(3, 1 / 3)
    thr = 1 / DELTA
    for i, p in enumerate(online_p(z, n_comm)):
        tot = c.sum()
        c = (1 - J) * c + J * tot / 3
        c = c * (1 + eps * (p - 0.5))
        if c.sum() >= thr:
            return i
    return None


martingale = martingale_jumper


def ks(z, n_comm, below=False):
    c = z[:n_comm]
    cut = np.quantile(c, 0.95)
    for i in range(KS_LEN, len(z) - n_comm + 1, KS_EVERY):
        w = z[n_comm + i - KS_LEN: n_comm + i]
        a, b = (c[c < cut], w[w < cut]) if below else (c, w)
        if len(b) >= 5 and ks_2samp(a, b).pvalue < KS_A:
            return i - 1
    return None


def cusum(z, n_comm, k=0.5, h=5.0):
    mu, sd = z[:n_comm].mean(), z[:n_comm].std() + 1e-12
    hi = lo = 0.0
    for i, v in enumerate((z[n_comm:] - mu) / sd):
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        if hi > h or lo > h:
            return i
    return None


def thinned(fn, k):
    """feed every k-th window value only (commissioning and operation), so that consecutive inputs are less
    correlated; returns the trigger index in original windows"""
    def run(z, n_comm):
        i = fn(z[::k], -(-n_comm // k))
        return None if i is None else i * k
    return run


def auto_thinned(fn, target=0.1, kmax=60):
    """choose the spacing from commissioning data only: the smallest lag k at which the autocorrelation of the
    commissioning window values falls below `target`; then monitor every k-th window"""
    def run(z, n_comm):
        c = (z[:n_comm] - z[:n_comm].mean()) / (z[:n_comm].std() + 1e-12)
        k = kmax
        for lag in range(1, min(kmax, n_comm // 4)):
            if abs(np.mean(c[:-lag] * c[lag:])) < target:
                k = lag
                break
        AUTO_K.append(k)
        return thinned(fn, k)(z, n_comm)
    return run


AUTO_K = []
DETECTORS = {"martingale_auto": auto_thinned(martingale_jumper),
             "martingale_thin5": thinned(martingale_jumper, 5), "martingale_thin20": thinned(martingale_jumper, 20),
             "martingale": martingale_jumper, "martingale_power": martingale_power, "ks_all": ks, "ks_below": lambda z, n: ks(z, n, True), "cusum": cusum}


def ar1(n, phi):
    e = rng.normal(size=n)
    x = np.empty(n); x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return x


res = []
import os
SKIP_SYNTH = bool(os.environ.get("SKIP_SYNTH"))
NAME = os.environ.get("NAME", CACHE.name)
# ---------------------------------------------------------------- synthetic null and changes
n = N_COMM + N_OP
gens = {"iid": lambda: rng.normal(size=n), "ar05": lambda: ar1(n, 0.5), "ar09": lambda: ar1(n, 0.9)}
for name, gen in ({} if SKIP_SYNTH else gens).items():
    for det, fn in DETECTORS.items():
        trig = [fn(gen(), N_COMM) for _ in range(REPS)]
        res.append(dict(kind="null", stream=name, detector=det, reps=REPS, horizon=N_OP,
                        p_false_trigger=float(np.mean([x is not None for x in trig]))))
        print(f"null {name:5s} {det:10s} P(false trigger) = {res[-1]['p_false_trigger']:.3f}", flush=True)
CHANGE_AT = 1_440                                # change one day into operation
changes = {"sudden+0.5": lambda m: np.where(m >= CHANGE_AT, 0.5, 0.0),
           "sudden+1": lambda m: np.where(m >= CHANGE_AT, 1.0, 0.0),
           "sudden-1": lambda m: np.where(m >= CHANGE_AT, -1.0, 0.0),
           "gradual+1": lambda m: np.clip((m - CHANGE_AT) / 1_440, 0, 1)}
idx_op = np.arange(N_OP)
for cname, shift in ({} if SKIP_SYNTH else changes).items():
    for det, fn in DETECTORS.items():
        delays, false_before = [], 0
        for _ in range(REPS):
            z = rng.normal(size=n)
            z[N_COMM:] += shift(idx_op)
            i = fn(z, N_COMM)
            if i is not None and i < CHANGE_AT:
                false_before += 1
            elif i is not None:
                delays.append(i - CHANGE_AT)
        res.append(dict(kind="change", stream=cname, detector=det, reps=REPS,
                        detected=len(delays) / REPS, false_before=false_before / REPS,
                        median_delay=float(np.median(delays)) if delays else None))
        print(f"change {cname:10s} {det:10s} detected {res[-1]['detected']:.2f} "
              f"median delay {res[-1]['median_delay']} false-before {false_before / REPS:.2f}", flush=True)

# ---------------------------------------------------------------- real streams (classifier score)
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

z_ = np.load(CACHE / "data.npz")
X, cat, grp, t = z_["X"], z_["label2"], z_["device"], z_["t"]
ent = z_["entity"] if "entity" in z_.files else grp
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"
s_all = np.full(len(X), np.nan)
folds = min(5, len(np.unique(grp)))
for tr, te in GroupKFold(folds, shuffle=True, random_state=0).split(X, cat, grp):
    labs = sorted(set(cat[tr])); yi = {c: i for i, c in enumerate(labs)}
    y = np.array([yi[c] for c in cat[tr]]); cnt = np.bincount(y).astype(float)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8)
    m.fit(X[tr], y, sample_weight=(len(y) / (len(labs) * cnt))[y])
    s_all[te] = 1 - m.predict_proba(X[te])[:, yi["benign"]]


GAP_MS = int(os.environ.get("GAP_MS", 0))      # split streams at gaps longer than this (0 = no split)


def window_medians(idx, with_start=False):
    w = t[idx] // WIN_MS
    order = np.argsort(t[idx])
    w, s = w[order], s_all[idx][order]
    uw, start = np.unique(w, return_index=True)
    med = np.array([np.median(a) for a in np.split(s, start[1:])])
    return (med, uw * WIN_MS) if with_start else med


def null_streams(e):
    """benign window medians of entity e, split into continuous segments (one capture session each)"""
    med, st = window_medians(np.where(ben & (ent == e))[0], with_start=True)
    if not GAP_MS:
        return [med]
    cut = np.where(np.diff(st) > GAP_MS)[0] + 1
    return np.split(med, cut)


for det, fn in DETECTORS.items():
    trig, lens = [], []
    for e in np.unique(ent[ben]):
        for zb in null_streams(e):
            if len(zb) < 60:
                continue
            nc = len(zb) // 3
            trig.append(fn(zb, nc) is not None); lens.append(len(zb) - nc)
    res.append(dict(kind="null", stream="real", detector=det, entities=len(trig), median_horizon=float(np.median(lens)),
                    p_false_trigger=float(np.mean(trig)) if trig else None))
    print(f"null real  {det:10s} entities {len(trig)} horizon {np.median(lens):.0f} "
          f"P(false trigger) = {res[-1]['p_false_trigger']}", flush=True)
    delays, n_streams = [], 0
    for e in np.unique(ent[ben]):
        zb = window_medians(np.where(ben & (ent == e))[0])
        att = np.where(~ben & (ent == e))[0]
        if len(zb) < 60 or len(att) == 0:
            continue
        za = window_medians(att)[:len(zb)]
        nc = len(zb) // 3
        z = np.concatenate([zb, za])
        i = fn(z, nc)
        n_streams += 1
        if i is not None and i >= len(zb) - nc:
            delays.append(i - (len(zb) - nc))
    res.append(dict(kind="change", stream="real benign->attack", detector=det, streams=n_streams,
                    detected=len(delays) / max(n_streams, 1),
                    median_delay=float(np.median(delays)) if delays else None))
    print(f"change real {det:10s} streams {n_streams} detected {res[-1]['detected']:.2f} "
          f"median delay {res[-1]['median_delay']}", flush=True)

json.dump(res, open(OUT / f"e3_monitor_{NAME}.json", "w"), indent=1)
print("done")
