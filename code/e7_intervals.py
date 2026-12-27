"""E7 (JISA revision): 95% cluster-bootstrap intervals for the E3c table (Table tab:adaptive) and the E6 summary.

Resampling unit: a (fold, split) pair, i.e. one draw of held-out devices and of added devices; families and
recalibrations within a unit are kept together, since they share devices.
usage: python e7_intervals.py"""
import json
from collections import defaultdict

import numpy as np

B, rng = 2000, np.random.default_rng(0)
ROWS = [("random", "oracle"), ("random", "naive"), ("random", "proposed"), ("random", "remove_argmax"),
        ("random", "selftrain"), ("adaptive", "oracle"), ("adaptive", "naive"), ("adaptive", "proposed"),
        ("adaptive", "remove_argmax"), ("adaptive", "selftrain")]
out = {}
for d in ["ciciiot2025", "farmflow"]:
    R = [r for r in json.load(open(f"results/e3_adaptive_{d}.json")) if r["eps"] == 0.2 and r["eps_bar"] == 0.2]
    units = sorted({(r["fold"], r["split"]) for r in R})
    for v, p in ROWS:
        g = defaultdict(list)
        for r in R:
            if r["variant"] == v and r["policy"] == p:
                g[(r["fold"], r["split"])].append(r)
        res = {}
        for key, f in [("fa", lambda r: r["benign_alarm"]), ("gt7", lambda r: float(r["benign_alarm"] > 0.07)),
                       ("rec", lambda r: r["recall_family"]), ("esc", lambda r: r["recall_evasive"])]:
            per = {u: [f(r) for r in g[u] if f(r) is not None] for u in units}
            point = np.mean([x for u in units for x in per[u]])
            bs = []
            for _ in range(B):
                draw = rng.choice(len(units), len(units))
                xs = [x for i in draw for x in per[units[i]]]
                bs.append(np.mean(xs))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[key] = [100 * point, 100 * lo, 100 * hi]
        out[f"{d}|{v}|{p}"] = res
        print(f"{d:12s} {v:9s} {p:14s} " + "  ".join(f"{k} {a:5.1f} [{b:5.1f},{c:5.1f}]" for k, (a, b, c) in res.items()))
json.dump(out, open("results/e7_intervals.json", "w"), indent=1)
