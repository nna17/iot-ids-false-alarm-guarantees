"""E6 with cut-offs set on public devices only (JISA revision, second-round hardening).

For each fold, the cut-off of each check is the q-th percentile of its value over clean recalibrations simulated on
the public validation devices of the training fold (e6_public_*.json); the farm's recalibrations are then flagged
against it. The false-flag rate on the farm's clean recalibrations is measured, not assumed.
Checks: canary (drop of the canaries' alarm rate), rise (threshold rise over the threshold in use, capped at score 1),
marked (share of recalibration records marked by screening), any (flagged by at least one of the three).
usage: python summarize_e6_public.py [percentile]   -> also writes results/e6_public_summary.json"""
import json
import sys

import numpy as np

Q = float(sys.argv[1]) if len(sys.argv) > 1 else 95.0
SIG = {"canary": lambda r: r["can0"] - r["can"], "rise": lambda r: min(r["q"], 1.0) - min(r["q0"], 1.0),
       "marked": lambda r: r["marked_share"]}
out = {}
for d in ["ciciiot2025", "farmflow"]:
    R = [r for r in json.load(open(f"results/e6_degradation_{d}.json")) if r["policy"] == "proposed"
         and (r["eps"] == 0 or r["eps_bar"] == max(r["eps"], 0.05))]
    P = json.load(open(f"results/e6_public_{d}.json"))
    cut = {k: {f: np.percentile([g(p) for p in P if p["fold"] == f], Q) for f in {p["fold"] for p in P}} for k, g in SIG.items()}

    def flags(r):
        fl = {k: (r["fold"] in cut[k]) and g(r) > cut[k][r["fold"]] for k, g in SIG.items()}
        fl["any"] = any(fl.values())
        fl["can|rise"] = fl["canary"] or fl["rise"]
        return fl

    print(f"== {d} (cut-offs at the {Q:g}th percentile of public clean recalibrations)")
    print(f"{'attacker':>9} {'eps':>5} {'n':>4} | " + " ".join(f"{k:>7}" for k in ["canary", "rise", "marked", "any", "can|rise"]) + " | escaping recall")
    rows = [("clean", 0.0)] + [(v, e) for v in ["random", "adaptive", "bound"] for e in [0.02, 0.05, 0.1, 0.2]]
    for v, e in rows:
        A = [r for r in R if r["eps"] == 0 and r["variant"] == "random"] if v == "clean" else \
            [r for r in R if r["variant"] == v and r["eps"] == e]
        F = [flags(r) for r in A]
        rate = {k: 100 * np.mean([f[k] for f in F]) for k in ["canary", "rise", "marked", "any", "can|rise"]}
        ev = 100 * np.mean([r["recall_evasive"] for r in A if r["recall_evasive"] is not None])
        out[f"{d}|{v}|{e}"] = dict(rate, escaping=ev, n=len(A))
        print(f"{v:>9} {e:5.2f} {len(A):4d} | " + " ".join(f"{rate[k]:7.0f}" for k in ["canary", "rise", "marked", "any", "can|rise"]) + f" | {ev:5.1f}")
json.dump(dict(percentile=Q, rows=out), open("results/e6_public_summary.json", "w"), indent=1)
