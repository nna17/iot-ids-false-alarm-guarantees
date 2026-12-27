"""Summarise E6: label-free signals of silent degradation after a recalibration.

A recalibration is flagged by
  canary   : the alarm rate on canaries (labelled public attack records) under the new threshold is lower than
             under the commissioning threshold q0 by more than D (absolute), for all canaries or for those that
             escape screening (either drop flags)
  rise     : the new threshold exceeds q0 and the commissioning devices' own alarm rate under it falls below
             alpha / 2 (the threshold moved into the benign tail by more than a factor two in rate)
For each dataset, attacker, eps, and policy: share of recalibrations flagged by each signal, and mean loss of
detection of escaping records. Clean (eps = 0) gives the false-flag rate.
usage: python summarize_e6.py results/e6_degradation_ciciiot2025.json [D]"""
import json
import sys
from collections import defaultdict

import numpy as np

R = json.load(open(sys.argv[1]))
D = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10


def flags(r):
    drop = (r["can0"] - r["can"]) > D
    drop_e = r["can_esc0"] is not None and r["can_esc"] is not None and (r["can_esc0"] - r["can_esc"]) > D
    return bool(drop or drop_e), bool(r["q"] > r["q0"] and r.get("fa_q_init", 1) < 0.025)


g = defaultdict(list)
for r in R:
    if r["eps_bar"] != max(r["eps"], 0.05) and not (r["eps"] == 0):
        continue
    g[(r["variant"], r["eps"], r["policy"])].append(r)

print(f"D = {D}")
print(f"{'attacker':>9} {'eps':>5} {'policy':>14} {'n':>5} | {'canFlag%':>8} | {'can':>5} {'can0':>5} {'canE':>5} {'canE0':>5} | "
      f"{'recEv%':>6} {'FA%':>5} {'q>q0%':>6}")
for (v, e, p), rs in sorted(g.items()):
    if p not in ("proposed", "naive", "remove_argmax"):
        continue
    fl = np.mean([flags(r)[0] for r in rs])
    m = lambda k: np.nanmean([np.nan if r[k] is None else r[k] for r in rs])
    up = np.mean([r["q"] > r["q0"] for r in rs])
    print(f"{v:>9} {e:5.2f} {p:>14} {len(rs):5d} | {100*fl:8.1f} | {100*m('can'):5.1f} {100*m('can0'):5.1f} "
          f"{100*m('can_esc'):5.1f} {100*m('can_esc0'):5.1f} | {100*m('recall_evasive'):6.1f} {100*m('benign_alarm'):5.1f} {100*up:6.1f}")
print("canaries per fold:", sorted({(r["fold"], r["n_can"], r["n_can_esc"]) for r in R}))
