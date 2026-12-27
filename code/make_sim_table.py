"""LaTeX table for E2c (simulation of device populations). usage: python make_sim_table.py results out.tex"""
import json
import sys
from pathlib import Path

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
r = [x for x in json.load(open(R / "e5c_simulation.json")) if not x["ties"]]
rows = []
for be in (0.1, 0.2):
    rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{$\\beta={be:g}$, $\\eta=0.05$: bound "
                f"{100 * (be + 0.05):g}\\%}}}} \\\\")
    for K in (5, 9, 15, 30, 60):
        g = {x["rule"]: x for x in r if x["K"] == K and x["m"] == 300 and x["alpha"] == 0.05 and x["beta"] == be}
        inf = g["tol"]["infinite"]
        tol_v = "--" if inf == 1 else f"{100 * g['tol']['violation']:.1f}"
        tol_r = "--" if inf == 1 else f"{100 * g['tol']['recall']:.1f}"
        rows.append(f"{K} & {100 * g['pooled']['violation']:.1f} & {100 * g['tuned']['violation']:.1f} & "
                    f"{'--' if g['group']['infinite'] == 1 else format(100 * g['group']['violation'], '.1f')} & {tol_v} & {100 * g['tuned']['recall']:.1f} & {tol_r} & "
                    f"{100 * inf:.0f} \\\\")
tex = r"""\begin{table}[t]
\centering
\caption{E2c: simulated device populations ($\alpha=5\%$, $m=300$ records per device, 2{,}000 populations per
row), in \%. Violation: probability that a new device's true false-alarm rate exceeds $\alpha$. Inf.: share of
infinite two-level thresholds.}
\label{tab:sim}
\small
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{@{}rccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Violation} & \multicolumn{2}{c}{Recall} & \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
$K$ & Pooled & Tuned & Group & Two-level & Tuned & Two-level & Inf. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
OUT.write_text(tex, encoding="utf-8")
print(tex)
