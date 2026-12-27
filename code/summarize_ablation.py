"""Summaries of e3_ablation: component ablation, coverage of the screening bound, certified vs uncertified.
usage: python summarize_ablation.py results"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
POL = ["naive", "remove", "remove+level", "remove+level+rank", "remove+level_thin", "remove+level+rank_thin",
       "oracle"]
for name in ["ciciiot2025", "farmflow"]:
    p = R / f"e3_ablation_{name}.json"
    if not p.exists():
        continue
    r = json.load(open(p))
    print(f"\n=== {name}: {len(r)} rows")
    print(f"{'policy':26s} {'FA e0':>6s} {'FA wc.2':>7s} {'FA r.1':>6s} {'Rec e0':>6s} {'Rec .1':>6s} {'Rec .2':>6s}"
          f" {'cert e0':>7s} {'cert .05':>8s} {'cert .2':>7s}")
    def m(pol, var, eps, eb, key):
        L = [x[key] for x in r if x["policy"] == pol and x["variant"] == var and x["eps"] == eps and x["eps_bar"] == eb]
        return 100 * np.mean(L) if L else np.nan
    for pol in POL:
        c = lambda var, e, eb: 100 - m(pol, var, e, eb, "abstain")
        print(f"{pol:26s} {m(pol,'random',0.0,0.05,'benign_alarm'):6.1f} {m(pol,'worstcase',0.2,0.2,'benign_alarm'):7.1f}"
              f" {m(pol,'random',0.1,0.1,'benign_alarm'):6.1f} {m(pol,'random',0.0,0.05,'recall_family'):6.1f}"
              f" {m(pol,'random',0.1,0.1,'recall_family'):6.1f} {m(pol,'random',0.2,0.2,'recall_family'):6.1f}"
              f" {c('random',0.0,0.05):7.0f} {c('random',0.05,0.05):8.0f} {c('random',0.2,0.2):7.0f}")
    # coverage of the screening bound: pi_bar >= pi_true, without contamination (benign R only)
    for pol in ["remove+level", "remove+level_thin"]:
        L = [x for x in r if x["policy"] == pol and x["variant"] == "random" and x["eps"] == 0.0]
        cov = np.mean([x["pi_bar"] >= x["pi_true"] for x in L])
        print(f"coverage {pol:20s} {100*cov:5.1f}%  (target {100*(1-0.05):.0f}%), mean pi_bar {np.mean([x['pi_bar'] for x in L]):.4f}"
              f", mean pi_true {np.mean([x['pi_true'] for x in L]):.4f}, lag median {np.median([x['lag'] for x in L])}")
    # certified vs uncertified operation of the full rule, over all random-variant cells
    for pol in ["remove+level+rank", "remove+level+rank_thin"]:
        L = [x for x in r if x["policy"] == pol and x["variant"] == "random"]
        for ab in [False, True]:
            S = [x for x in L if x["abstain"] == ab]
            if not S:
                continue
            fa = np.array([x["benign_alarm"] for x in S]); rc = np.array([x["recall_family"] for x in S])
            print(f"{pol:24s} {'uncertified' if ab else 'certified  '} share {100*len(S)/len(L):5.1f}%  "
                  f"FA mean {100*fa.mean():5.2f}% (share > alpha+2pt: {100*(fa>0.07).mean():4.1f}%)  recall {100*rc.mean():5.1f}%")

# ---- review 6: same recalibrations, end-to-end, and matched false-alarm level
for name in ["ciciiot2025", "farmflow"]:
    p = R / f"e3_ablation_{name}.json"
    if not p.exists():
        continue
    r = json.load(open(p))
    key = lambda x: (x["fold"], x["split"], x["family"], x["variant"], x["eps"], x["eps_bar"])
    by = {}
    for x in r:
        by.setdefault(x["policy"], {})[key(x)] = x
    prop, rem = by["remove+level+rank"], by["remove"]
    print(f"\n=== {name}: matched comparisons (random variant, all eps)")
    for lab, sel in [("certified subset", lambda x: not x["abstain"]), ("uncertified subset", lambda x: x["abstain"]),
                     ("end to end (all)", lambda x: True)]:
        ks = [k for k, x in prop.items() if k[3] == "random" and sel(x)]
        fa_p = np.array([prop[k]["benign_alarm"] for k in ks]); fa_r = np.array([rem[k]["benign_alarm"] for k in ks])
        rc_p = np.array([prop[k]["recall_family"] for k in ks]); rc_r = np.array([rem[k]["recall_family"] for k in ks])
        print(f"{lab:20s} n={len(ks):5d}  FA proposed {100*fa_p.mean():5.2f} vs removal {100*fa_r.mean():5.2f}  "
              f">7%: {100*(fa_p>.07).mean():4.1f} vs {100*(fa_r>.07).mean():4.1f}  recall {100*rc_p.mean():5.1f} vs {100*rc_r.mean():5.1f}")
    ks = [k for k in prop if k[3] == "random"]
    fa_p = np.array([prop[k]["benign_alarm"] for k in ks])
    print(f"proposed end-to-end FA {100*fa_p.mean():.2f}, sd {100*fa_p.std():.2f}, >7% {100*(fa_p>.07).mean():.1f}%, "
          f"recall {100*np.mean([prop[k]['recall_family'] for k in ks]):.1f}")
    for am in ["0.03", "0.035", "0.04", "0.045"]:
        d = by.get(f"remove_a{am}")
        if not d:
            continue
        fa = np.array([d[k]["benign_alarm"] for k in ks]); rc = np.array([d[k]["recall_family"] for k in ks])
        print(f"removal at alpha={am:5s} FA {100*fa.mean():5.2f}, sd {100*fa.std():.2f}, >7% {100*(fa>.07).mean():4.1f}%, recall {100*rc.mean():5.1f}")
