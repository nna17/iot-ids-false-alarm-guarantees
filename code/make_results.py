"""Generate the LaTeX tables of the Results section from the result files.
usage: python make_results.py results ../paper_ids/results_tables.tex"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
tex = []


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def pct(v, d=1):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f}"


def rng(vals, d=1):
    vals = [v for v in vals if v is not None]
    return "--" if not vals else f"{pct(np.mean(vals), d)} ({pct(min(vals), d)}--{pct(max(vals), d)})"


# ------------------------------------------------------------------ E1 detection under shift
def e1_rows(r, name):
    out = []
    g = collections.defaultdict(list)
    for m in r:
        g[(m["scheme"], m["model"])].append(m)
    for model, label in [("lgbm", "LightGBM"), ("xgb", "XGBoost"), ("rf", "Random forest"), ("mlp", "MLP")]:
        ra, gr = g.get(("random", model), []), g.get(("group", model), [])
        if not ra or not gr:
            continue
        # macro-recall on classes evaluated in every group fold and in the random folds (identical class set)
        common = set.intersection(*[set(x["recall"]) for x in ra + gr])
        mr = lambda L: [np.mean([x["recall"][c] for c in common]) for x in L]
        out.append(f"{name} & {label} & {rng([x['macro_f1'] for x in ra])} & {rng([x['macro_f1'] for x in gr])} & "
                   f"{rng(mr(ra))} & {rng(mr(gr))} & {rng([x['benign_fpr'] for x in gr])} & "
                   f"{rng([x['attack_detect'] for x in gr])} \\\\")
    return out


rows = []
c = load("e1_ciciiot2025_label2_all.json") or load("e1_ciciiot2025_label2.json")
if c:
    rows += e1_rows(c, "CICIIoT2025")
f = load("e1_e1_label2_v2.json")
if f:
    rows += ["\\addlinespace"] + e1_rows(f, "Farm-Flow")
tex += [r"""\begin{table*}[t]
\centering
\caption{E1: detection with random partitions and with partitions that hold out whole devices (CICIIoT2025,
five folds) or capture months (Farm-Flow, three folds). Values are means over folds, in \%, with the range in
parentheses. Macro-recall is computed on the classes evaluated in every fold, so that both partitions are
compared on the same task. Benign false-positive rate and attack alarm rate (attack records not classified as
benign) are for the held-out partitions.}
\label{tab:e1}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Dataset & Model & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{Macro-recall (common classes)} & Benign FPR & Attack alarm \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
 & & Random & Held out & Random & Held out & held out & held out \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E1 label audit
a = load("e1_ff_audit_rf.json") or load("e1_ff_audit.json")
if a:
    rows = []
    for fp in [True, False]:
        for lab in ["capture", "corrected"]:
            L = [x for x in a if x.get("part") == "A" and x.get("labels") == lab and x.get("fingerprints") == fp]
            if not L:
                continue
            rnd = [x for x in L if x["split"] == "random"][0]
            mon = [x for x in L if x["split"].startswith("month")]
            vs = f"{pct(rnd.get('vs_corrected_macro_f1'))}" if lab == "capture" else "--"
            arp = rnd["recall"].get("Arp_Spoofing")
            rows.append(f"Re-extracted & {'capture' if lab == 'capture' else 'corrected'} & "
                        f"{'kept' if fp else 'removed'} & {pct(rnd['macro_f1'])} & {vs} & "
                        f"{rng([x['macro_f1'] for x in mon])} & {pct(arp)} \\\\")
    for fp in [True, False]:
        L = [x for x in a if x.get("part") == "B" and x.get("fingerprints") == fp]
        if L:
            x = L[0]
            rows.append(f"Published table & published & {'kept' if fp else 'removed'} & {pct(x['macro_f1'])} & -- & -- & "
                        f"{pct(x['recall'].get('Arp_Spoofing'))} \\\\")
    tex += [r"""\begin{table*}[t]
\centering
\caption{E1 label audit on Farm-Flow (random forest, \%): capture labels, as in the published tables, against
corrected labels on identical records, with host fingerprints kept or removed.}
\label{tab:audit}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lllccccc@{}}
\toprule
Records & Labels & Fingerprints & Macro-F1, random split & Scored on corrected labels & Macro-F1, month held out & ARP-spoofing recall \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E2 fixed calibration
def e2_block(r, name):
    out = []
    base = [x for x in r if x["drop"] is None]
    for sc, lab in [("clf", "Classifier"), ("comb", "Combined"), ("iso", "Isolation forest")]:
        for a_ in [0.01, 0.05]:
            g = {se: [x for x in base if x["score"] == sc and x["setting"] == se and x["alpha"] == a_]
                 for se in ["public", "local", "local_redraw"]}
            if not g["local"]:
                continue
            det = [np.mean(list(x["attack_alarm"].values())) for x in g["local"]]
            out.append(f"{name} & {lab} & {pct(a_, 0)} & {rng([x['benign_alarm'] for x in g['public']], 2)} & "
                       f"{rng([x['benign_alarm'] for x in g['local']], 2)} & "
                       f"{rng([x['benign_alarm'] for x in g['local_redraw']], 2)} & {rng(det)} \\\\")
    return out


rows = []
E2C = "e2_ciciiot2025_tiefix.json" if (R / "e2_ciciiot2025_tiefix.json").exists() else "e2_ciciiot2025.json"
for fname, name in [(E2C, "CICIIoT2025"), ("e2_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if r:
        rows += (["\\addlinespace"] if rows else []) + e2_block(r, name)
tex += [r"""\begin{table*}[t]
\centering
\caption{E2: benign alarm rate on held-out devices or months for a fixed calibration, in \%, mean over folds
with range. \emph{Other devices}: calibrated on public benign records of the training devices; \emph{own,
time split}: calibrated on the first part of the held-out entities' benign traffic and tested on the rest;
\emph{own, redrawn}: mean of 100 random calibration draws (the quantity the guarantee bounds). Detection: share
of attack records alarmed with the own, time-split calibration.}
\label{tab:e2}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llccccc@{}}
\toprule
Dataset & Score & $\alpha$ & Other devices & Own, time split & Own, redrawn & Detection \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# leave-one-family-out
rows = []
for fname, name in [(E2C, "CICIIoT2025"), ("e2_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if not r:
        continue
    lo = [x for x in r if x["drop"] is not None and x["setting"] == "local" and x["alpha"] == 0.01]
    for fam in sorted({x["drop"] for x in lo}):
        v = {sc: [x["attack_alarm"].get(fam) for x in lo if x["drop"] == fam and x["score"] == sc] for sc in
             ["clf", "iso", "comb"]}
        n = len(v["clf"])
        rows.append(f"{name} & {fam.replace('_', ' ')} & {n} & {pct(np.nanmean(v['clf']))} & "
                    f"{pct(np.nanmean(v['comb']))} & {pct(np.nanmean(v['iso']))} \\\\")
tex += [r"""\begin{table*}[t]
\centering
\caption{E2: share of a left-out attack family that raises an alarm ($\alpha=0.01$, own calibration), in \%,
mean over the folds in which the family occurs.}
\label{tab:lofo}
\small
\begin{tabular}{@{}llcccc@{}}
\toprule
Dataset & Left-out family & Folds & Classifier & Combined & Isolation forest \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{table*}
"""]

# ------------------------------------------------------------------ E3 recalibration
POL = [("static", "No recalibration"), ("naive", "Naive"), ("removal", "Removal only"),
       ("inf_mark", "Suspicious kept at $+\\infty$"), ("inflated_nomark", "Rank inflation only"),
       ("srm_final", "Proposed rule"), ("oracle", "Clean (labels needed)")]
rows = []
for fname, name in [("e3_recal_ciciiot2025.json", "CICIIoT2025"), ("e3_recal_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if not r:
        continue
    rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
    for pol, lab in POL:
        def cell(variant, eps, eps_bar, what):
            L = [x for x in r if x["policy"] == pol and x["variant"] == variant and x["eps"] == eps
                 and x["eps_bar"] == eps_bar]
            return np.mean([x[what] for x in L]) if L else None
        av = [x for x in r if x["policy"] == pol and x["eps"] == 0.0 and x["abstain"] is not None]
        avail = pct(1 - np.mean([x["abstain"] for x in av]), 0) if av else "100"
        rows.append(f"{lab} & {pct(cell('random', 0.0, 0.05, 'benign_alarm'))} & "
                    f"{pct(cell('worstcase', 0.2, 0.2, 'benign_alarm'))} & "
                    f"{pct(cell('random', 0.1, 0.1, 'benign_alarm'))} & "
                    f"{pct(cell('random', 0.0, 0.05, 'recall_family'))} & "
                    f"{pct(cell('random', 0.1, 0.1, 'recall_family'))} & "
                    f"{pct(cell('random', 0.2, 0.2, 'recall_family'))} & {avail} \\\\")
tex += [r"""\begin{table*}[t]
\centering
\caption{E3: recalibration after new devices or hosts are added ($\alpha=5\%$), in \%, mean over folds,
device splits, and contaminating families. FA: benign alarm rate on the added entities' later traffic.
Recall: share of the contaminating family's held-out records alarmed. Worst case: hidden records scored as
the most benign traffic. Availability: share of recalibrations with a certified threshold, without
contamination.}
\label{tab:e3}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Policy & FA, $\varepsilon=0$ & FA, worst case $\varepsilon=0.2$ & FA, $\varepsilon=0.1$ & Recall, $\varepsilon=0$ & Recall, $\varepsilon=0.1$ & Recall, $\varepsilon=0.2$ & Availability \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E3 ablation and certification
ABL = [("naive", "Naive recalibration"), ("remove", "(1) Removal at $\\tau^*$"),
       ("remove+level", "(1)+(2) level correction"), ("remove+level+rank", "(1)+(2)+(3) proposed rule"),
       ("remove+level+rank_thin", "Proposed, thinned $\\bar\\pi$"), ("oracle", "Clean (labels needed)")]
rows = []
for fname, name in [("e3_ablation_ciciiot2025.json", "CICIIoT2025"), ("e3_ablation_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if not r:
        continue
    def mm(pol, var, eps, eb, key, cond=None):
        L = [x for x in r if x["policy"] == pol and x["variant"] == var and x["eps"] == eps and x["eps_bar"] == eb
             and (cond is None or cond(x))]
        return float(np.mean([x[key] for x in L])) if L else None
    rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
    for pol, lab in ABL:
        cert = [x for x in r if x["policy"] == pol and x["variant"] == "random" and not x["abstain"]]
        fa_c = pct(np.mean([x["benign_alarm"] for x in cert])) if pol.startswith("remove+level") and cert else "--"
        av = mm(pol, "random", 0.0, 0.05, "abstain")
        rows.append(f"{lab} & {pct(mm(pol, 'random', 0.0, 0.05, 'benign_alarm'))} & "
                    f"{pct(mm(pol, 'worstcase', 0.2, 0.2, 'benign_alarm'))} & "
                    f"{pct(mm(pol, 'random', 0.1, 0.1, 'recall_family'))} & "
                    f"{pct(mm(pol, 'random', 0.2, 0.2, 'recall_family'))} & {fa_c} & "
                    f"{pct(1 - av, 0)} & {pct(1 - mm(pol, 'random', 0.05, 0.05, 'abstain'), 0)} & "
                    + (pct(np.mean([x['pi_bar'] >= x['pi_true'] for x in r if x['policy'] == pol and
                                    x['variant'] == 'random' and x['eps'] == 0.0]), 0)
                       if pol.startswith("remove+level") else "--") + " \\\\")
tex += [r"""\begin{table*}[t]
\centering
\caption{E3 ablation of the recalibration rule ($\alpha=5\%$, screening level $\tau^*$), in \%. When the rule
cannot certify, removal at $\alpha$ is applied. FA: benign alarm rate; worst case: hidden records scored as the
most benign traffic. Certified: share of recalibrations with a certified threshold. Coverage: share of
recalibrations in which $\bar\pi$ bounds the screening rate of later benign traffic (target 95\%).}
\label{tab:ablation}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{FA} & \multicolumn{2}{c}{Recall of hidden family} & FA when & \multicolumn{2}{c}{Certified} & Coverage \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){7-8}
Rule & $\varepsilon=0$ & worst case $\varepsilon=0.2$ & $\varepsilon=0.1$ & $\varepsilon=0.2$ & certified & $\varepsilon=0$ & $\varepsilon=0.05$ & of $\bar\pi$ \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E3 matched comparison (review 6)
cells = {}
for fname, name in [("e3_ablation_ciciiot2025.json", "CICIIoT2025"), ("e3_ablation_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if not r:
        continue
    by = {}
    for x in r:
        if x["variant"] == "random":
            by.setdefault(x["policy"], {})[(x["fold"], x["split"], x["family"], x["eps"], x["eps_bar"])] = x
    prop = by["remove+level+rank"]
    allk = list(prop)
    cert = [k for k in allk if not prop[k]["abstain"]]
    stat = lambda d, ks: (np.mean([d[k]["benign_alarm"] for k in ks]), np.mean([d[k]["benign_alarm"] > 0.07 for k in ks]),
                          np.mean([d[k]["recall_family"] for k in ks]))
    # stricter fixed level whose end-to-end false-alarm rate is closest to the rule's (chosen after the fact)
    fa_p = stat(prop, allk)[0]
    lv = min([a for a in ("0.03", "0.035", "0.04", "0.045") if f"remove_a{a}" in by],
             key=lambda a: abs(stat(by[f"remove_a{a}"], allk)[0] - fa_p))
    plug = by.get("plugin"); pub = by.get("remove_public")
    cert_pl = [k for k in allk if plug and not plug[k]["abstain"]]
    cells[name] = [("Removal at $\\alpha$, all recalibrations", stat(by["remove"], allk))]
    if pub:
        cells[name].append(("Removal, level fixed on public data, all", stat(pub, allk)))
    cells[name].append((f"Removal at {100 * float(lv):g}\\% (matched after the fact), all",
                        stat(by[f"remove_a{lv}"], allk)))
    if plug:
        cells[name].append(("Plug-in correction, all (end to end)", stat(plug, allk)))
    cells[name] += [("Proposed rule, all (end to end)", stat(prop, allk)),
                     ("Removal at $\\alpha$, recalibrations the rule certified", stat(by["remove"], cert))]
    if plug:
        cells[name].append(("Plug-in correction, recalibrations it certified", stat(plug, cert_pl)))
    cells[name].append(("Proposed rule, recalibrations it certified", stat(prop, cert)))
if cells:
    names = list(cells)
    rows = []
    nrow = len(cells[names[0]])
    split_at = [i for i, (l_, _) in enumerate(cells[names[0]]) if l_.startswith("Proposed rule, all")][0]
    for i in range(nrow):
        lab = cells[names[0]][i][0]
        vals = " & ".join(f"{pct(cells[n][i][1][0])} & {pct(cells[n][i][1][1], 0)} & {pct(cells[n][i][1][2])}" for n in names)
        rows.append(f"{lab} & {vals} \\\\" + ("\n\\addlinespace" if i == split_at else ""))
    hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(names)))
    sub = " & ".join("FA & FA $>7\\%$ & Recall" for _ in names)
    tex += [r"""\begin{table*}[t]
\centering
\caption{E3: label-free alternatives against the proposed rule on the same recalibrations ($\alpha=5\%$, all
contamination levels), in \%. Public-data level: chosen on public validation devices before the farm is seen.
Plug-in: the level correction with the observed marked share instead of the Clopper--Pearson bound. FA $>7\%$:
share of recalibrations whose false-alarm rate exceeds 7\%.}
\label{tab:matched}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}l""" + "ccc" * len(names) + r"""@{}}
\toprule
 & """ + hdr + r""" \\
""" + cm + r"""
Rule & """ + sub + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E3 monitor
mc, mf = load("e3_monitor_ciciiot2025.json"), load("e3_monitor_farmflow.json")
DET = [("martingale_auto", "Martingale, Simple Jumper, thinned"), ("martingale", "Martingale, Simple Jumper"),
       ("martingale_power", "Martingale, power mixture"), ("ks_all", "Repeated KS test"), ("cusum", "CUSUM")]
rows = []
if mc:
    def g(src, kind, stream, det, what):
        L = [x for x in (src or []) if x["kind"] == kind and x["stream"] == stream and x["detector"] == det]
        return L[0].get(what) if L else None
    for det, lab in DET:
        d1 = g(mc, "change", "sudden+1", det, "median_delay")
        dr = g(mc, "change", "real benign->attack", det, "median_delay")
        rows.append(f"{lab} & {pct(g(mc, 'null', 'iid', det, 'p_false_trigger'))} & "
                    f"{pct(g(mc, 'null', 'ar05', det, 'p_false_trigger'))} & "
                    f"{pct(g(mc, 'null', 'ar09', det, 'p_false_trigger'))} & "
                    f"{pct(g(mc, 'null', 'real', det, 'p_false_trigger'))} & "
                    f"{pct(g(mf, 'null', 'real', det, 'p_false_trigger'))} & "
                    f"{pct(g(mc, 'change', 'sudden+1', det, 'detected'), 0)} ({'--' if d1 is None else int(d1)}) & "
                    f"{pct(g(mc, 'change', 'real benign->attack', det, 'detected'), 0)} ({'--' if dr is None else int(dr)}) \\\\")
tex += [r"""\begin{table*}[t]
\centering
\caption{E3 change monitor ($\delta=1\%$), in \%: probability of at least one false trigger on stable synthetic
(AR: autoregressive) and real benign streams, and share of changes detected (median delay in windows).}
\label{tab:monitor}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & \multicolumn{5}{c}{False triggers} & \multicolumn{2}{c}{Detection (delay)} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
Detector & Independent & AR 0.5 & AR 0.9 & CICIIoT2025 & Farm-Flow & Shift 1 sd & Real attack \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E3 monitor at matched false-trigger rate
mm_ = load("e3_monitor_matched_ciciiot2025.json")
if mm_:
    LAB = {"martingale_auto": "Martingale, Simple Jumper, thinned", "martingale": "Martingale, Simple Jumper",
           "cusum": "CUSUM", "ks_all": "Repeated KS test"}
    g_ = {(x["kind"], x["detector"]): x for x in mm_}
    rows = []
    for det, lab in LAB.items():
        s_, r_ = g_.get(("synthetic_ar05", det)), g_.get(("real", det))
        d = lambda x: "--" if x is None or x["median_delay"] is None else f"{x['median_delay']:.0f}"
        rows.append(f"{lab} & {pct(s_['nominal_false'], 0)} & {pct(s_['matched_false'], 0)} & {pct(s_['detected'], 0)} & {d(s_)} & "
                    f"{pct(r_['nominal_false'], 0)} & {pct(r_['matched_false_check'], 0)} & {pct(r_['detected'], 0)} & {d(r_)} \\\\")
    tex += [r"""\begin{table*}[t]
\centering
\caption{E3: change detectors with thresholds calibrated to the same false-trigger rate (5\%), in \%. Synthetic:
autoregressive streams (coefficient 0.5), sustained shift of one standard deviation, 200 replicates per set.
Real: CICIIoT2025 benign streams of half of the devices calibrate the threshold, the other half check it, and
benign-to-attack streams of all 38 devices measure detection. Nominal: false triggers with each detector's
textbook threshold. Delay: median, in windows.}
\label{tab:monitor_matched}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Synthetic, AR 0.5} & \multicolumn{4}{c}{CICIIoT2025} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Detector & Nominal & Matched & Detected & Delay & Nominal & Matched (check) & Detected & Delay \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]

# ------------------------------------------------------------------ E4 alerts and edge cost
rows, edge = [], []
for fname, name in [("e4_ciciiot2025.json", "CICIIoT2025"), ("e4_farmflow.json", "Farm-Flow")]:
    r = load(fname)
    if not r:
        continue
    edge += [(name, x) for x in r if x.get("kind") == "edge"]
    r = [x for x in r if x.get("kind") != "edge"]
    for win in sorted({x["win_s"] for x in r}):
        for mode in ["pooled", "grouped", "per_entity"]:
            L = [x for x in r if x["win_s"] == win and x["mode"] == mode]
            if not L:
                continue
            fl = np.mean([x["floor"] for x in L])
            cert = [x for x in L if x["certified"] and abs(x["budget"] - x["floor"] * 2) < 1e-6]
            e1_ = [x for x in L if x["budget"] == 1.0]; e5_ = [x for x in L if x["budget"] == 5.0]
            lowc = lambda X_: [np.mean([v for c_, v in x["alert_recall"].items() if c_ in
                                        {"mitm", "recon", "bruteforce", "web", "Arp_Spoofing", "Port_Scanning"}] or [np.nan])
                               for x in X_]
            lowr = lambda X_: [np.mean([v for c_, v in x["record_recall"].items() if c_ in
                                        {"mitm", "recon", "bruteforce", "web", "Arp_Spoofing", "Port_Scanning"}] or [np.nan])
                               for x in X_]
            num = lambda v: "--" if v is None or not np.isfinite(v) else f"{v:.1f}"
            mean_or_none = lambda X_, k_: float(np.mean([x[k_] for x in X_])) if X_ else None
            rows.append(f"{name} & {win:.0f} & {mode.replace('_', ' ')} & {num(fl)} & "
                        f"{num(mean_or_none(cert, 'budget'))} / {num(mean_or_none(cert, 'false_alerts_per_day'))} & "
                        f"{num(mean_or_none(e5_, 'false_alerts_per_day'))} & "
                        f"{num(mean_or_none(e1_, 'false_alerts_per_day'))} & "
                        f"{pct(np.nanmean(lowc(cert)) if cert else None, 0)} / {pct(np.nanmean(lowr(cert)) if cert else None, 0)} \\\\")
tex += [r"""\begin{table*}[t]
\centering
\caption{E4: false alerts per day for the whole farm. Floor: smallest budget certifiable from the window
calibration data (Eq.~\ref{eq:budget}). Certified: budget set at twice the floor, and the observed false alerts
per day. Estimated: budgets of 5 and 1 per day, below the floor, set by a binomial tail model and therefore not
certified. Low-rate recall: alert recall of low-rate families at the certified budget / record-level recall, in
\%. Rates are scaled from the test traffic to a day.}
\label{tab:e4}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lllccccc@{}}
\toprule
Dataset & Window (s) & Calibration & Floor & Certified: budget / observed & Estimated 5: observed & Estimated 1: observed & Low-rate recall: alerts / records \\
\midrule"""] + rows + [r"""\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""]
if edge:
    x = edge[0][1]
    tex.append(f"% edge cost: batch {x['latency_batch_us']:.1f} us/record, single {x['latency_single_ms']:.2f} ms/record, "
               f"model {x['model_bytes'] / 1e6:.2f} MB, train {x['train_s']:.0f} s\n")
    Path(OUT).with_name("edge_cost.json").write_text(json.dumps([dict(dataset=n, **y) for n, y in edge], indent=1))

# compact tables stay in the Results section; the detailed tables behind the figures go to the appendix
import os
MAIN = tuple(os.environ.get("MAIN_TABLES", "tab:audit,tab:ablation,tab:matched,tab:monitor").split(","))
blocks = ["\\begin{table" + b for b in "\n".join(tex).split("\\begin{table")[1:]]
main_ = [b for b in blocks if any(f"\\label{{{l}}}" in b for l in MAIN)]
app_ = [b for b in blocks if b not in main_]
Path(OUT).write_text("\n".join(main_), encoding="utf-8")
Path(OUT).with_name("results_appendix.tex").write_text(
    "\n".join(b.replace("[t]", "[p]", 1) for b in app_), encoding="utf-8")
print("written", OUT)
