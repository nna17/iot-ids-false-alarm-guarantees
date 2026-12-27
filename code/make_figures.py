"""Generate the result figures (vector PDF) of the Results section from the result files.
usage: python make_figures.py results ../paper_ids/figures"""
import collections
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
# validated categorical palette, fixed order; markers and line styles give a second encoding for print
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.4,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})
FULL, HALF = 7.0, 3.4      # inches: two-column and one-column width


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("written", OUT / name)


# ------------------------------------------------------------------ E1: random vs held-out macro-F1
DS = [("e1_ciciiot2025_label2_all.json", "CICIIoT2025 (held-out devices)"),
      ("e1_e1_label2_v2.json", "Farm-Flow (held-out months)")]
MODELS = [("lgbm", "LightGBM"), ("xgb", "XGBoost"), ("rf", "Random forest"), ("mlp", "MLP")]
fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.9), sharex=True)
for ax, (f, title) in zip(axs, DS):
    r = load(f)
    g = collections.defaultdict(list)
    for m in r:
        g[(m["scheme"], m["model"])].append(m["macro_f1"])
    for i, (mk, lab) in enumerate(MODELS):
        ra, gr = g.get(("random", mk)), g.get(("group", mk))
        if not ra or not gr:
            continue
        y = len(MODELS) - 1 - i
        ax.plot([100 * np.mean(gr), 100 * np.mean(ra)], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter(100 * np.array(gr), np.full(len(gr), y), s=10, color=C2, alpha=0.45, lw=0, zorder=2)
        ax.scatter(100 * np.mean(gr), y, s=36, color=C2, marker="s", zorder=3, edgecolor="white", lw=0.8,
                   label="Held out (mean, folds)" if i == 0 else None)
        ax.scatter(100 * np.mean(ra), y, s=36, color=C1, marker="o", zorder=3, edgecolor="white", lw=0.8,
                   label="Random partition" if i == 0 else None)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([lab for _, lab in MODELS][::-1])
    ax.set_title(title, loc="left")
    ax.set_xlabel("Macro-F1 (%)")
    ax.set_xlim(40, 101)
    ax.grid(axis="y", visible=False)
axs[0].legend(loc="lower left")
fig.tight_layout(w_pad=2)
save(fig, "res_e1.pdf")

# ------------------------------------------------------------------ E2: achieved vs target alarm rate
E2C = "e2_ciciiot2025_tiefix.json" if (R / "e2_ciciiot2025_tiefix.json").exists() else "e2_ciciiot2025.json"
SET = [("public", "Other devices or months", C2, "^"), ("local", "Own traffic, time split", C1, "o"),
       ("local_redraw", "Own traffic, redrawn", C3, "s")]
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True)
for ax, (f, title) in zip(axs, [(E2C, "CICIIoT2025"), ("e2_farmflow.json", "Farm-Flow")]):
    r = [x for x in load(f) if x["drop"] is None and x["score"] == "clf"]
    alphas = sorted({x["alpha"] for x in r})
    for j, (se, lab, col, mk) in enumerate(SET):
        for k, a in enumerate(alphas):
            v = np.array([x["benign_alarm"] for x in r if x["setting"] == se and x["alpha"] == a])
            if not len(v):
                continue
            xpos = k + (j - 1) * 0.22
            ax.scatter(np.full(len(v), xpos), 100 * np.maximum(v, 1e-4), s=12, color=col, alpha=0.5, lw=0,
                       marker=mk)
            ax.scatter(xpos, 100 * max(v.mean(), 1e-4), s=40, color=col, marker=mk, edgecolor="white", lw=0.8,
                       label=lab if k == 0 else None, zorder=3)
        ax.hlines([100 * a for a in alphas], [k - 0.45 for k in range(len(alphas))],
                  [k + 0.45 for k in range(len(alphas))], color=INK, lw=0.9, linestyles="--",
                  label="Target $\\alpha$" if j == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"$\\alpha$ = {100 * a:g}%" for a in alphas])
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Benign alarm rate on test (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
save(fig, "res_e2.pdf")

# ------------------------------------------------------------------ E3: recall and false alarms vs contamination
EPS = [(0.0, 0.05), (0.02, 0.05), (0.05, 0.05), (0.1, 0.1), (0.2, 0.2)]
POL = [("static", "No recalibration", MUTED, "x", ":"), ("naive", "Naive", C2, "v", "-"),
       ("removal", "Removal only", C4, "D", "--"), ("srm_final", "Proposed rule", C1, "o", "-"),
       ("oracle", "Clean data (labels)", C3, "s", "-.")]
fig, axs = plt.subplots(2, 2, figsize=(FULL, 3.6), sharex=True)
for col, (f, title) in enumerate([("e3_recal_ciciiot2025.json", "CICIIoT2025"),
                                  ("e3_recal_farmflow.json", "Farm-Flow")]):
    r = [x for x in load(f) if x["variant"] == "random"]
    idx = collections.defaultdict(list)
    for x in r:
        idx[(x["policy"], x["eps"], x["eps_bar"])].append(x)
    for pol, lab, c, mk, ls in POL:
        xs = [e for e, eb in EPS if idx[(pol, e, eb)]]
        rec = [100 * np.mean([x["recall_family"] for x in idx[(pol, e, eb)]]) for e, eb in EPS if idx[(pol, e, eb)]]
        fa = [100 * np.mean([x["benign_alarm"] for x in idx[(pol, e, eb)]]) for e, eb in EPS if idx[(pol, e, eb)]]
        xs = [100 * e for e in xs]
        axs[0, col].plot(xs, rec, color=c, marker=mk, ls=ls, ms=4, label=lab)
        axs[1, col].plot(xs, fa, color=c, marker=mk, ls=ls, ms=4)
    axs[1, col].axhline(5, color=INK, lw=0.9, ls="--")
    axs[1, col].text(19.5, 4.6, "target $\\alpha$", va="top", ha="right", fontsize=6.5, color=MUTED)
    axs[0, col].set_title(title, loc="left")
    axs[0, col].set_ylim(0, 102)
    axs[1, col].set_xlabel("Hidden attack share $\\varepsilon$ in recalibration traffic (%)")
    axs[1, col].set_xticks([0, 2, 5, 10, 20])
axs[0, 0].set_ylabel("Recall of hidden\nfamily (%)")
axs[1, 0].set_ylabel("Benign alarm\nrate (%)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
save(fig, "res_e3.pdf")

# ------------------------------------------------------------------ E4: observed false alerts vs budget
fig, ax = plt.subplots(figsize=(HALF, 3.0))
MODE = [("pooled", "Pooled", C1, "o"), ("grouped", "Grouped by device type", C4, "D"),
        ("per_entity", "Per device or host", C2, "^")]
lo, hi = 0.5, 3000
for f in ["e4_ciciiot2025.json", "e4_farmflow.json"]:
    r = [x for x in load(f) if x.get("kind") != "edge"]
    for mode, lab, c, mk in MODE:
        # one point per window length and budget level, mean over folds
        g = collections.defaultdict(list)
        for x in r:
            if x["mode"] == mode and np.isfinite(x["budget"]):
                lvl = x["budget"] if x["budget"] in (1.0, 5.0) else round(x["budget"] / x["floor"])
                g[(x["win_s"], lvl, x["certified"])].append(x)
        for (_, _, cert), L in g.items():
            b = np.mean([x["budget"] for x in L]); o = max(np.mean([x["false_alerts_per_day"] for x in L]), lo)
            ax.scatter(b, o, s=22, marker=mk, color=c if cert else "white", edgecolor=c, lw=1.0, zorder=3)
ax.plot([lo, hi], [lo, hi], color=INK, lw=0.9, ls="--")
ax.text(2500, 1100, "observed = budget", rotation=37, ha="right", va="bottom", fontsize=6.5, color=MUTED)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Budget $B$ (false alerts per day)")
ax.set_ylabel("Observed false alerts per day")
from matplotlib.lines import Line2D
hd = [Line2D([], [], ls="", marker=mk, color=c, label=lab) for _, lab, c, mk in MODE]
hd += [Line2D([], [], ls="", marker="o", color=MUTED, label="Certified (filled)"),
       Line2D([], [], ls="", marker="o", mfc="white", color=MUTED, label="Estimated (hollow)")]
ax.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)
fig.tight_layout()
save(fig, "res_e4.pdf")
