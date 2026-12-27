"""JISA revision (R4): compact summary tables of E1 (macro-F1 across models) and E4 (alert budgets).
Writes results_summary.tex into the revised manuscript folder.
usage: python make_summary_tables.py ../submission_jisa_r1/manuscript"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R, OUT = Path("results"), Path(sys.argv[1])
MODELS = [("lgbm", "LightGBM"), ("xgb", "XGBoost"), ("rf", "Random forest"), ("mlp", "MLP")]


def e1(f):
    g = defaultdict(list)
    for m in json.load(open(R / f)):
        g[(m["scheme"], m["model"])].append(m)
    rows = {}
    for mk, _ in MODELS:
        ra, gr = g[("random", mk)], g[("group", mk)]
        rows[mk] = (100 * np.mean([x["macro_f1"] for x in ra]), 100 * np.mean([x["macro_f1"] for x in gr]),
                    100 * np.min([x["macro_f1"] for x in gr]), 100 * np.mean([x["attack_detect"] for x in gr]),
                    100 * np.mean([x["benign_fpr"] for x in gr]))
    return rows


A, Bf = e1("e1_ciciiot2025_label2_all.json"), e1("e1_e1_label2_v2.json")
t1 = [r"\begin{table*}[t]", r"\centering",
      r"\caption[Summary of E1]{\rev{Summary of E1: macro-F1 (\%) with random partitions and on held-out devices (CICIIoT2025) or capture "
      r"months (Farm-Flow), mean over folds and worst fold; attack detection (\%): attack records classified as any "
      r"attack; benign FPR (\%): benign records classified as an attack, without calibration. Held-out columns are "
      r"means over folds.}}",
      r"\label{tab:e1summary}", r"\small", r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
      r" & \multicolumn{5}{c}{CICIIoT2025} & \multicolumn{5}{c}{Farm-Flow} \\",
      r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
      r"Model & Random & Held out & Worst & Detect. & FPR & Random & Held out & Worst & Detect. & FPR \\", r"\midrule"]
for mk, lab in MODELS:
    a, b = A[mk], Bf[mk]
    t1.append(f"{lab} & " + " & ".join(f"{v:.1f}" for v in a) + " & " + " & ".join(f"{v:.1f}" for v in b) + r" \\")
t1 += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]

# E4: one window length per dataset (60 s on CICIIoT2025, 300 s on Farm-Flow)
MODE = [("pooled", "Pooled"), ("grouped", "Within device type"), ("per_entity", "Per device or host")]
t2 = [r"\begin{table}[t]", r"\centering",
      r"\caption[Summary of E4]{\rev{Summary of E4 (false alerts per day; windows of 60~s on CICIIoT2025 and 300~s on Farm-Flow; means over "
      r"folds). Floor: smallest budget certifiable from the window calibration data (Eq.~\eqref{eq:budget}), mean and range over folds. "
      r"Certified: budget set at twice the floor and the false alerts observed, means over the folds where it could be certified. Below floor: budget of 5 per day "
      r"set with a binomial model, which cannot be certified. Recall: alert-level recall at the certified budget, averaged over all "
      r"attack families (the text reports instead the share of record-level recall kept for low-rate families).}}",
      r"\label{tab:e4summary}", r"\small", r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
      r" & & & \multicolumn{2}{c}{Certified} & Below floor & \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
      r"Data & Calibration & Floor & Budget & Observed & Observed & Recall \\", r"\midrule"]
for f, name, w in [("e4_ciciiot2025.json", "CICIIoT2025", 60.0), ("e4_farmflow.json", "Farm-Flow", 300.0)]:
    r = [x for x in json.load(open(R / f)) if x.get("kind") != "edge" and x["win_s"] == w]
    first = True
    for mode, lab in MODE:
        rm = [x for x in r if x["mode"] == mode and np.isfinite(x["budget"])]
        if not rm:
            continue
        cert = [x for x in rm if x["certified"] and x["budget"] not in (1.0, 5.0) and round(x["budget"] / x["floor"]) == 2]
        b5 = [x for x in rm if x["budget"] == 5.0]
        fl = [x["floor"] for x in rm if np.isfinite(x["floor"])]
        n_inf = len({x["fold"] for x in rm if not np.isfinite(x["floor"])})
        n_f = len({x["fold"] for x in rm})
        cell = lambda L, k: f"{np.mean([x[k] for x in L]):.0f}" if L else "--"
        rec = f"{100 * np.mean([np.mean(list(x['alert_recall'].values())) for x in cert]):.0f}\\%" if cert else "--"
        t2.append(f"{name if first else ''} & {lab} & {np.mean(fl):.0f} [{min(fl):.0f}--{max(fl):.0f}]{"$^a$" if n_inf else ""} & {cell(cert, 'budget')} & "
                  f"{cell(cert, 'false_alerts_per_day')} & {cell(b5, 'false_alerts_per_day')} & {rec} \\\\")
        first = False
    t2.append(r"\midrule" if name == "CICIIoT2025" else r"\bottomrule")
t2 += [r"\end{tabular}", r"\end{adjustbox}",
       r"\par\smallskip\footnotesize $^a$Over the folds where it is finite; in folds with too few windows per host the "
       r"floor is infinite and no budget can be certified.", r"\end{table}"]
(OUT / "results_summary_e1.tex").write_text("\n".join(t1) + "\n", encoding="utf8")
(OUT / "results_summary_e4.tex").write_text("\n".join(t2) + "\n", encoding="utf8")
print("\n".join(t1 + t2))
