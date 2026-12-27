"""Summary of e3_adaptive: mean benign false alarms, share of recalibrations above 7%, recall, evasive recall.
usage: python summarize_adaptive.py results/e3_adaptive_ciciiot2025.json"""
import json
import sys

import numpy as np

r = json.load(open(sys.argv[1]))
POL = ["oracle", "naive", "remove", "remove_argmax", "plugin", "proposed", "selftrain"]
for v in ["random", "adaptive", "bound"]:
    print(f"\n== {v}")
    print(f"{'eps':>5} {'ebar':>5} {'policy':>10} {'n':>4} {'FA%':>6} {'>7%':>5} {'rec%':>6} {'recEv%':>7} {'abst%':>6}")
    for eps, eb in sorted({(x["eps"], x["eps_bar"]) for x in r if x["variant"] == v}):
        for p in POL:
            s = [x for x in r if x["variant"] == v and x["eps"] == eps and x["eps_bar"] == eb and x["policy"] == p]
            if not s:
                continue
            fa = np.array([x["benign_alarm"] for x in s]); rc = np.array([x["recall_family"] for x in s])
            ev = [x["recall_evasive"] for x in s if x["recall_evasive"] is not None]
            ab = np.mean([x["abstain"] for x in s])
            print(f"{eps:5.2f} {eb:5.2f} {p:>10} {len(s):4d} {100*fa.mean():6.2f} {100*(fa > .07).mean():5.1f} "
                  f"{100*rc.mean():6.1f} {100*np.mean(ev) if ev else float('nan'):7.1f} {100*ab:6.1f}")
s = [x for x in r if x["policy"] == "naive" and x["variant"] == "adaptive" and x["eps"] == 0.1]
print("\nescaping pool size per family (median):", np.median([x["n_esc_pool"] for x in s]) if s else None,
      " families with escaping records:", len({(x['fold'], x['family']) for x in s}))
