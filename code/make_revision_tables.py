"""JISA revision 1: LaTeX tables for E5b (daily cycles) and E6 (silent degradation), from the result files.
Writes results_e5.tex and results_e6.tex into the revised manuscript folder. Captions are wrapped in \\rev{}
(yellow highlight in the revised manuscript), with a plain short caption for the list of tables.
usage: python make_revision_tables.py ../submission_jisa_r1/manuscript"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(sys.argv[1])

# ---------------------------------------------------------------- E5b
R = json.load(open("results/e5b_diurnal_sim.json"))
get = lambda rho, c, m, run: next(r for r in R if r["rho"] == rho and r["comm"] == c and r["method"] == m and r["run"] == run)
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption[E5: simulated daily cycles]{\rev{E5: simulated daily cycles and dependence ($\alpha=5\%$, 500 replicates, "
     r"14 days of operation). FA: benign false-alarm rate over operation; worst 4~h: mean over replicates of the highest "
     r"rate among the six four-hour periods of the day; $\rho$: autocorrelation of consecutive records, five minutes "
     r"apart. Pooled: one conformal threshold on all commissioning records (the paper's rule); per period: one threshold "
     r"per four-hour period; ACI: adaptive conformal inference with every alarm fed back as an error. Recall: share of "
     r"attack records flagged while a low-and-slow attacker sends 20\% of the records for three days.}}",
     r"\label{tab:temporal}", r"\small", r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{Pooled} & \multicolumn{2}{c}{Per period} & \multicolumn{2}{c}{ACI} & "
     r"\multicolumn{2}{c}{Recall under attack} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
     r"$\rho$ & Commissioning & FA & Worst 4~h & FA & Worst 4~h & FA & Worst 4~h & Pooled & ACI \\", r"\midrule"]
CN = {"6h": "6 hours", "1d": "1 day", "3d": "3 days", "7d": "7 days"}
for i, rho in enumerate([0.0, 0.9, 0.99]):
    for j, c in enumerate(["6h", "1d", "3d", "7d"]):
        cells = []
        for m in ["pooled", "hourbin", "aci"]:
            b = get(rho, c, m, "benign")
            cells += [f"{100 * b['fa']:.1f}", f"{100 * b['worst_bin']:.1f}"]
        cells += [f"{100 * get(rho, c, 'pooled', 'attack')['recall']:.0f}", f"{100 * get(rho, c, 'aci', 'attack')['recall']:.0f}"]
        L.append(f"{(f'{rho:g}' if j == 0 else '')} & {CN[c]} & " + " & ".join(cells) + r" \\")
    if i < 2:
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
(OUT / "results_e5.tex").write_text("\n".join(L) + "\n", encoding="utf8")
print("\n".join(L))

# ---------------------------------------------------------------- E6
# Three label-free checks; cut-offs set per fold on clean recalibrations simulated on public devices only
# (e6_public_*.json, 95th percentile); AUC is threshold-free and compares with the farm's clean recalibrations.
SIG = {"canary": lambda r: r["can0"] - r["can"], "rise": lambda r: min(r["q"], 1.0) - min(r["q0"], 1.0),
       "marked": lambda r: r["marked_share"]}


def e6(name):
    R = [r for r in json.load(open(f"results/e6_degradation_{name}.json")) if r["policy"] == "proposed"
         and (r["eps"] == 0 or r["eps_bar"] == max(r["eps"], 0.05))]
    P = json.load(open(f"results/e6_public_{name}.json"))
    cut = {k: {f: np.percentile([g(p) for p in P if p["fold"] == f], 95) for f in {p["fold"] for p in P}}
           for k, g in SIG.items()}
    flag = lambda r, k: r["fold"] in cut[k] and SIG[k](r) > cut[k][r["fold"]]
    clean = [r for r in R if r["eps"] == 0 and r["variant"] == "random"]
    ev = lambda rs: 100 * np.mean([r["recall_evasive"] for r in rs if r["recall_evasive"] is not None])
    fl = lambda rs: (f"{100 * np.mean([flag(r, 'canary') for r in rs]):.0f}",
                     f"{100 * np.mean([flag(r, 'canary') or flag(r, 'rise') for r in rs]):.0f}")
    out = {("clean", 0.0): ("--", "--", "--") + fl(clean) + (f"{ev(clean):.0f}",)}
    for v in ["random", "adaptive", "bound"]:
        for e in [0.02, 0.05, 0.1, 0.2]:
            A = [r for r in R if r["variant"] == v and r["eps"] == e]
            aucs = []
            for k, g in SIG.items():
                c, a = [g(r) for r in clean], [g(r) for r in A]
                aucs.append(f"{roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(a))], np.r_[c, a]):.2f}")
            out[(v, e)] = tuple(aucs) + fl(A) + (f"{ev(A):.0f}",)
    return out


A, Bf = e6("ciciiot2025"), e6("farmflow")
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption[E6: label-free checks for silent degradation]{\rev{E6: label-free checks after screened recalibration "
     r"($\alpha=5\%$). AUC: separation of poisoned from clean recalibrations (0.5: none; 1: perfect) by the canary "
     r"check, the threshold rise, and the screened share. Flagged: share of recalibrations flagged, in \%, with cut-offs "
     r"set on clean recalibrations simulated on public devices only (95th percentile), by the canary check alone and by "
     r"the canary check or the threshold rise; the clean row is the share of the farm's clean recalibrations flagged (on Farm-Flow, those flagged had lost detection through benign session shift, see text). Escaping: detection of "
     r"the family's held records that escape screening, in \%.}}",
     r"\label{tab:degradation}", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{6}{c}{CICIIoT2025} & \multicolumn{6}{c}{Farm-Flow} \\",
     r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
     r" & & \multicolumn{3}{c}{AUC} & \multicolumn{2}{c}{Flagged} & & \multicolumn{3}{c}{AUC} & \multicolumn{2}{c}{Flagged} & \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}\cmidrule(lr){12-13}",
     r"Attacker & $\varepsilon$ & Canary & Rise & Screened & Canary & Either & Escaping & Canary & Rise & Screened & "
     r"Canary & Either & Escaping \\", r"\midrule",
     "Clean & 0 & " + " & ".join(A[("clean", 0.0)]) + " & " + " & ".join(Bf[("clean", 0.0)]) + r" \\"]
NAMES = {"random": "Random", "adaptive": "White-box", "bound": "Bounding"}
for v in ["random", "adaptive", "bound"]:
    L.append(r"\addlinespace")
    for k, e in enumerate([0.02, 0.05, 0.1, 0.2]):
        L.append(f"{NAMES[v] if k == 0 else ''} & {e:g} & " + " & ".join(A[(v, e)]) + " & " + " & ".join(Bf[(v, e)]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
(OUT / "results_e6.tex").write_text("\n".join(L) + "\n", encoding="utf8")
print("\n".join(L))
