"""Prospective screening-only baselines vs the proposed rule (review 8), on identical recalibrations.
usage: python summarize_prospective.py results"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
POL = [("remove", "removal at alpha"), ("remove_public", "removal at level fixed on public data"),
       ("plugin", "plug-in correction (observed marked share)"), ("remove+level+rank", "proposed rule")]
for name in ["ciciiot2025", "farmflow"]:
    p = R / f"e3_ablation_{name}.json"
    if not p.exists():
        continue
    r = json.load(open(p))
    by = {}
    for x in r:
        if x["variant"] == "random":
            by.setdefault(x["policy"], {})[(x["fold"], x["split"], x["family"], x["eps"], x["eps_bar"])] = x
    if "plugin" not in by:
        print(name, "no prospective baselines in file"); continue
    ks = list(by["remove+level+rank"])
    print(f"\n=== {name}  ({len(ks)} recalibrations, random contamination, all eps)")
    for subset, sel in [("all", lambda k: True), ("eps=0", lambda k: k[3] == 0.0),
                        ("eps>=0.1", lambda k: k[3] >= 0.1)]:
        kk = [k for k in ks if sel(k)]
        print(f"  -- {subset} (n={len(kk)})")
        for pol, lab in POL:
            d = by[pol]
            fa = np.array([d[k]["benign_alarm"] for k in kk]); rc = np.array([d[k]["recall_family"] for k in kk])
            ab = np.mean([d[k]["abstain"] for k in kk])
            print(f"  {lab:45s} FA {100*fa.mean():5.2f}  >7% {100*(fa>.07).mean():5.1f}  "
                  f">alpha {100*(fa>.05).mean():5.1f}  recall {100*rc.mean():5.1f}  uncertified {100*ab:5.1f}")
