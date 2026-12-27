"""E3c: change detectors compared at a matched false-trigger rate (review 6).

Each detector produces a statistic path; it triggers when the statistic reaches a threshold h. Instead of each
detector's nominal threshold, h is set so that the probability of any false trigger over the monitoring period
equals TARGET on calibration null streams, and detection is then compared on change streams:
  synthetic: AR(1) phi=0.5 null streams (calibration and test drawn independently), sustained +1 sd shift
  real     : benign window-median streams of half of the entities (calibration), the other half (false-trigger
             check), and benign->attack streams of all entities (detection)
Detectors: Simple Jumper martingale with automatic thinning (log capital), the same without thinning, two-sided
CUSUM (k=0.5), repeated two-sample KS test (-log10 p every 60 windows on the last 60 windows).

usage: python e3_monitor_matched.py cache/ciciiot2025 results [window_ms]"""
import bisect
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WIN_MS = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000
TARGET, REPS = 0.05, int(os.environ.get("REPS", 200))
N_COMM, N_OP, CHANGE_AT = 360, 10_080, 1_440
NAME = os.environ.get("NAME", CACHE.name)
GAP_MS = int(os.environ.get("GAP_MS", 0))
rng = np.random.default_rng(1)


def online_p(z, n_comm):
    ref = sorted(z[:n_comm])
    out = []
    for v in z[n_comm:]:
        lo, hi = bisect.bisect_left(ref, v), bisect.bisect_right(ref, v)
        out.append(min(max(((len(ref) - hi) + rng.uniform() * (hi - lo + 1)) / (len(ref) + 1), 1e-12), 1 - 1e-12))
        bisect.insort(ref, v)
    return np.array(out)


def path_jumper(z, n_comm, J=0.01):
    """log10 capital of the Simple Jumper after each operation window"""
    eps = np.array([-1.0, 0.0, 1.0]); c = np.full(3, 1 / 3); out = []
    for p in online_p(z, n_comm):
        tot = c.sum(); c = (1 - J) * c + J * tot / 3; c = c * (1 + eps * (p - 0.5))
        out.append(np.log10(c.sum()))
    return np.array(out)


def auto_lag(z, n_comm, target=0.1, kmax=60):
    c = (z[:n_comm] - z[:n_comm].mean()) / (z[:n_comm].std() + 1e-12)
    for lag in range(1, min(kmax, n_comm // 4)):
        if abs(np.mean(c[:-lag] * c[lag:])) < target:
            return lag
    return kmax


def path_jumper_auto(z, n_comm):
    k = auto_lag(z, n_comm)
    pth = path_jumper(z[::k], -(-n_comm // k))
    return np.repeat(pth, k)[: len(z) - n_comm]          # statistic held between thinned windows


def path_cusum(z, n_comm, k=0.5):
    mu, sd = z[:n_comm].mean(), z[:n_comm].std() + 1e-12
    hi = lo = 0.0; out = []
    for v in (z[n_comm:] - mu) / sd:
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k); out.append(max(hi, lo))
    return np.array(out)


def path_ks(z, n_comm, every=60, length=60):
    c = z[:n_comm]; out = np.zeros(len(z) - n_comm); cur = 0.0
    for i in range(len(z) - n_comm):
        if i + 1 >= length and (i + 1) % every == 0:
            cur = -np.log10(max(ks_2samp(c, z[n_comm + i + 1 - length: n_comm + i + 1]).pvalue, 1e-300))
        out[i] = cur
    return out


DET = {"martingale_auto": path_jumper_auto, "martingale": path_jumper, "cusum": path_cusum, "ks_all": path_ks}
NOMINAL = {"martingale_auto": 2.0, "martingale": 2.0, "cusum": 5.0, "ks_all": 2.0}   # 1/delta=100, h=5, p<0.01


def first(pth, h):
    i = np.argmax(pth >= h)
    return int(i) if pth[i] >= h else None


def calibrate(maxes):
    """smallest threshold with empirical P(max >= h) <= TARGET"""
    m = np.sort(np.asarray(maxes))
    k = int(np.ceil((1 - TARGET) * len(m)))
    return float(np.nextafter(m[min(k, len(m) - 1)], np.inf)) if k < len(m) else float(np.nextafter(m[-1], np.inf))


def ar1(n, phi):
    e = rng.normal(size=n); x = np.empty(n); x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return x


res = []
n = N_COMM + N_OP
if not os.environ.get("SKIP_SYNTH"):
    for det, fn in DET.items():
        cal = [fn(ar1(n, 0.5), N_COMM).max() for _ in range(REPS)]
        h = calibrate(cal)
        fa = np.mean([fn(ar1(n, 0.5), N_COMM).max() >= h for _ in range(REPS)])
        fa_nom = np.mean([m >= NOMINAL[det] for m in cal])
        delays, hits = [], 0
        for _ in range(REPS):
            z = ar1(n, 0.5); z[N_COMM + CHANGE_AT:] += 1.0
            i = first(fn(z, N_COMM), h)
            if i is not None and i >= CHANGE_AT:
                hits += 1; delays.append(i - CHANGE_AT)
        res.append(dict(kind="synthetic_ar05", detector=det, threshold=h, nominal_false=float(fa_nom),
                        matched_false=float(fa), detected=hits / REPS,
                        median_delay=float(np.median(delays)) if delays else None))
        print(res[-1], flush=True)

# ---------------------------------------------------------------- real streams
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

z_ = np.load(CACHE / "data.npz")
X, cat, grp, t = z_["X"], z_["label2"], z_["device"], z_["t"]
ent = z_["entity"] if "entity" in z_.files else grp
X = np.sign(X) * np.log1p(np.abs(X))
ben = cat == "benign"
s_all = np.full(len(X), np.nan)
for tr, te in GroupKFold(min(5, len(np.unique(grp))), shuffle=True, random_state=0).split(X, cat, grp):
    labs = sorted(set(cat[tr])); yi = {c: i for i, c in enumerate(labs)}
    y = np.array([yi[c] for c in cat[tr]]); cnt = np.bincount(y).astype(float)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8)
    m.fit(X[tr], y, sample_weight=(len(y) / (len(labs) * cnt))[y])
    s_all[te] = 1 - m.predict_proba(X[te])[:, yi["benign"]]


def window_medians(idx, with_start=False):
    w = t[idx] // WIN_MS; order = np.argsort(t[idx]); w, s = w[order], s_all[idx][order]
    uw, start = np.unique(w, return_index=True)
    med = np.array([np.median(a) for a in np.split(s, start[1:])])
    return (med, uw * WIN_MS) if with_start else med


nulls, changes = [], []
for e in np.unique(ent[ben]):
    med, st = window_medians(np.where(ben & (ent == e))[0], with_start=True)
    segs = np.split(med, np.where(np.diff(st) > GAP_MS)[0] + 1) if GAP_MS else [med]
    nulls += [(str(e), sg) for sg in segs if len(sg) >= 60]
    att = np.where(~ben & (ent == e))[0]
    if len(med) >= 60 and len(att):
        changes.append((med, window_medians(att)[:len(med)]))
ents = sorted({e for e, _ in nulls})
cal_e = set(ents[::2])                                   # half of the entities calibrate, the other half check
for det, fn in DET.items():
    mx = {i: fn(sg, len(sg) // 3).max() for i, (_, sg) in enumerate(nulls)}
    cal = [mx[i] for i, (e, _) in enumerate(nulls) if e in cal_e]
    chk = [mx[i] for i, (e, _) in enumerate(nulls) if e not in cal_e]
    h = calibrate(cal)
    delays, hits = [], 0
    for zb, za in changes:
        nc = len(zb) // 3
        i = first(fn(np.concatenate([zb, za]), nc), h)
        if i is not None and i >= len(zb) - nc:
            hits += 1; delays.append(i - (len(zb) - nc))
    res.append(dict(kind="real", detector=det, threshold=h, n_cal=len(cal), n_check=len(chk),
                    nominal_false=float(np.mean([v >= NOMINAL[det] for v in mx.values()])),
                    matched_false_check=float(np.mean([v >= h for v in chk])) if chk else None,
                    detected=hits / max(len(changes), 1), streams=len(changes),
                    median_delay=float(np.median(delays)) if delays else None))
    print(res[-1], flush=True)
json.dump(res, open(OUT / f"e3_monitor_matched_{NAME}.json", "w"), indent=1)
print("done")
