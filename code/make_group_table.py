"""LaTeX table for E2b, group-level calibration of new devices and hosts.
usage: python make_group_table.py results out.tex"""
import json
import sys
from pathlib import Path

import numpy as np

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SRC = [("e5_group_ciciiot2025.json", "device", "CICIIoT2025 (new devices)"),
       ("e5_group_farmflow_hosts.json", "host", "Farm-Flow (new hosts)")]
RULES = [("pooled", "Pooled calibration on other devices"), ("group_b0.2", "Group-level, $\\beta=0.2$"),
         ("group_b0.1", "Group-level, $\\beta=0.1$"), ("own", "Own earlier traffic (needs data)")]


def cell(L, a):
    fa = np.array([x["benign_alarm"] for x in L]); rc = [x["recall"] for x in L if x["recall"] is not None]
    return fa, (np.mean(rc) if rc else np.nan)


data = {}
for f, unit, lab in SRC:
    r = [x for x in json.load(open(R / f)) if x["unit"] == unit and x.get("K_requested", 0) == 0]
    data[lab] = r
rows = []
for rule, lab in RULES:
    vals = []
    for _, _, dl in SRC:
        r = data[dl]
        fa1, _ = cell([x for x in r if x["rule"] == rule and x["alpha"] == 0.01], 0.01)
        fa5, rc5 = cell([x for x in r if x["rule"] == rule and x["alpha"] == 0.05], 0.05)
        vals += [f"{100 * (fa1 > 0.01).mean():.0f}", f"{100 * fa5.mean():.1f}", f"{100 * (fa5 > 0.05).mean():.0f}",
                 f"{100 * rc5:.1f}"]
    rows.append(f"{lab} & " + " & ".join(vals) + " \\\\")
K = {dl: int(np.median([x["K"] for x in data[dl]])) for _, _, dl in SRC}
n = {dl: len({(x.get("fold"), x.get("half"), x.get("month"), x["group"]) for x in data[dl]}) for _, _, dl in SRC}
names = [dl for _, _, dl in SRC]
tex = r"""\begin{table*}[t]
\centering
\caption{E2b: calibration for devices or hosts without traffic of their own, in \%. Share $>\alpha$: share of new
devices or hosts whose benign alarm rate exceeds $\alpha$ (the group-level rule bounds it by $\beta$). Calibration
groups: """ + f"{K[names[0]]} devices ({n[names[0]]} evaluations) and {K[names[1]]} hosts ({n[names[1]]} evaluations)" + r""".}
\label{tab:group}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{""" + names[0] + r"""} & \multicolumn{4}{c}{""" + names[1] + r"""} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & $\alpha=1\%$ & \multicolumn{3}{c}{$\alpha=5\%$} & $\alpha=1\%$ & \multicolumn{3}{c}{$\alpha=5\%$} \\
\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}
Rule & Share $>\alpha$ & FA & Share $>\alpha$ & Recall & Share $>\alpha$ & FA & Share $>\alpha$ & Recall \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
OUT.write_text(tex, encoding="utf-8")
print(tex)
