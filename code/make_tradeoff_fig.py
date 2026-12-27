"""E2b reliability-recall trade-off figure (CICIIoT2025): share of new devices above alpha against recall.
usage: python make_tradeoff_fig.py results ../paper_v3/figures"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
sw = json.load(open(R / "e5b_tol_ciciiot2025_sweep_sweep.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, a in zip(axs, (0.05, 0.01)):
    S = [x for x in sw if x["alpha"] == a]
    # pooled threshold at every stricter level (the same in every (beta, eta) block): a curve
    pool = {}
    for x in S:
        if x["rule"].startswith("pooled_a") and x["beta"] == 0.1 and x["eta"] == 0.05:
            pool[float(x["rule"][8:])] = x
    lv = sorted(pool)
    ax.plot([100 * pool[l]["recall"] for l in lv], [100 * pool[l]["share"] for l in lv], color=MUTED, lw=1.2,
            marker=".", ms=3, label="Pooled threshold, any level (needs new-device results to choose)")
    p0 = [x for x in S if x["rule"] == "pooled" and x["beta"] == 0.1 and x["eta"] == 0.05][0]
    ax.scatter(100 * p0["recall"], 100 * p0["share"], color=INK, marker="x", s=30, zorder=4,
               label=r"Pooled at $\alpha$")
    for be, mk in ((0.1, "o"), (0.2, "s"), (0.3, "^")):
        t = [x for x in S if x["rule"] == "pooled_tuned_cal" and x["beta"] == be and x["eta"] == 0.05][0]
        ax.scatter(100 * t["recall"], 100 * t["share"], color=C2, marker=mk, s=26, zorder=4,
                   edgecolor="white", lw=0.6, label=rf"Pooled, tuned on calibration devices, $\beta$={be}")
        for eta, fill in ((0.05, True), (0.1, False)):
            g = [x for x in S if x["rule"] == "tol" and x["beta"] == be and x["eta"] == eta][0]
            ax.scatter(100 * g["recall"], 100 * g["share"], marker=mk, s=30, zorder=5,
                       color=C1 if fill else "white", edgecolor=C1, lw=1.0,
                       label=rf"Two-level rule, $\beta$={be}, $\eta$={eta}")
            if g["infinite"] > 0 and not getattr(ax, "_noted", False):
                ax.annotate(f"two-level thresholds infinite\nin {100 * g['infinite']:.0f}% of evaluations",
                            (100 * g["recall"], 100 * g["share"]), textcoords="offset points", xytext=(10, 14),
                            fontsize=6.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
                ax._noted = True
    ax.set_title(rf"CICIIoT2025, $\alpha$ = {100 * a:g}%", loc="left")
    ax.set_xlabel("Recall on new devices' attacks (%)")
axs[0].set_ylabel(r"New devices above $\alpha$ (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.22), fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "res_e2b.pdf", bbox_inches="tight", pad_inches=0.02)
print("written", OUT / "res_e2b.pdf")
