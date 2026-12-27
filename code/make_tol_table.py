"""LaTeX table for E2b (two-level device calibration with matched and prospective baselines).
usage: python make_tol_table.py results out.tex"""
import json
import sys
from pathlib import Path

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SRC = [("e5b_tol_ciciiot2025_summary.json", "CICIIoT2025, 38 devices"),
       ("e5b_tol_farmflow_hosts_summary.json", "Farm-Flow, 12 hosts")]
CASES = [(0.05, 0.1, 0.05), (0.01, 0.1, 0.1)]
ROWS = [("pooled", "Pooled threshold at $\\alpha$"),
        ("pooled_tuned_cal", "Pooled, level tuned on calibration devices"),
        ("group", "Order statistic of per-device conformal thresholds"),
        ("tol", "Two-level rule (Proposition~\\ref{prop:group})"),
        ("pooled_match", "Pooled, level matched to the two-level rule after the fact")]


def get(summ, a, be, eta, rule):
    for x in summ:
        if x["alpha"] == a and x["beta"] == be and x["eta"] == eta and (
                x["rule"] == rule or (rule == "pooled_match" and x["rule"].startswith("pooled_matchFA"))):
            return x
    return None


data = [json.load(open(R / f)) for f, _ in SRC]
lines = []
for a, be, eta in CASES:
    lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{$\\alpha={100 * a:g}\\%$, $\\beta={be:g}$, "
                 f"$\\eta={eta:g}$ (bound {100 * (be + eta):g}\\%)}}}} \\\\")
    for rule, lab in ROWS:
        cells = []
        for summ in data:
            x = get(summ, a, be, eta, rule)
            cells += ["--"] * 3 if x is None else [
                f"{100 * x['share']:.0f} [{100 * x['share_lo']:.0f}, {100 * x['share_hi']:.0f}]",
                f"{100 * x['fa']:.1f}", f"{100 * x['recall']:.1f}"]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
tex = r"""\begin{table*}[t]
\centering
\caption{E2b: thresholds for devices or hosts without traffic of their own, in \%. Share: new devices whose
benign alarm rate exceeds $\alpha$, with a 95\% bootstrap interval over devices; FA: mean benign alarm rate;
recall on the new devices' attack records. The matched pooled level uses the new devices' results and is not
available in practice.}
\label{tab:group}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{""" + SRC[0][1] + r"""} & \multicolumn{3}{c}{""" + SRC[1][1] + r"""} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Rule & Share $>\alpha$ & FA & Recall & Share $>\alpha$ & FA & Recall \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
OUT.write_text(tex, encoding="utf-8")
print(tex)
