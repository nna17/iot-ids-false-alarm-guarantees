"""E1 label audit (Farm-Flow).
A. Identical re-extracted records and features, two label versions:
   capture labels  - every record carries the class of its capture (the published scheme; Normal -> benign)
   corrected labels- labels of ff_label.py (attacker signature, ARP replies, background benign)
   crossed with host fingerprints kept (TTL, initial TCP windows) or removed.
   Records: those kept by the corrected labelling (no 'excluded'); deduplicated on features + both labels, so the
   record set is identical across conditions. Splits: random stratified 80/20 (as in published work) and
   leave-one-capture-month-out. Capture-label models are also scored against the corrected labels.
B. Reproduction on the published flow table (Farm-Flows.csv), random 80/20, with and without its window-size
   (host fingerprint) columns.

usage: python ff_audit.py cache/farmflow ../data/farmflow/raw/Datasets/Farm-Flows.csv results"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split

C, PUB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SEED = 0
import os
CW = os.environ.get("CW", "balanced")                # "none": no class weighting (robustness check)
TAG = os.environ.get("TAG", "")
P = dict(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8,
         class_weight=None if CW == "none" else "balanced")
res = []


CLF = os.environ.get("CLF", "lgbm")


def fit_eval(Xtr, ytr, Xte, yte, extra_truth=None):
    if CLF == "rf":       # stable under contradictory labels (no learning-rate dynamics)
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=100, n_jobs=16, class_weight="balanced", random_state=SEED)
        m.fit(Xtr, ytr)
    else:
        m = lgb.LGBMClassifier(**P).fit(Xtr, ytr)
    pred = m.predict(Xte)
    present = sorted(set(yte))
    out = dict(macro_f1=float(f1_score(yte, pred, labels=present, average="macro", zero_division=0)),
               classes=present,
               recall={c: float(r) for c, r in zip(present, recall_score(yte, pred, labels=present, average=None,
                                                                          zero_division=0))})
    if extra_truth is not None:                     # capture-label model scored against corrected labels
        pc = sorted(set(extra_truth))
        out["vs_corrected_macro_f1"] = float(f1_score(extra_truth, pred, labels=pc, average="macro", zero_division=0))
        out["vs_corrected_recall"] = {c: float(r) for c, r in
                                      zip(pc, recall_score(extra_truth, pred, labels=pc, average=None, zero_division=0))}
    return out


# ------------------------------------------------------------------ A. identical records, two label versions
d = pd.read_pickle(C / "flows_labelled.pkl")
d = d[d.label != "excluded"].copy()
d["cap_label"] = d.capture_class.replace({"Normal": "benign"})
d["cap_month"] = pd.to_datetime(d.t_start, unit="s", utc=True).dt.strftime("%Y-%m")
META = ["t_start", "t_end", "proto", "src_mac", "dst_mac", "src", "dst", "src_port", "dst_port", "service",
        "capture_class", "month", "label", "reason", "cap_label", "cap_month"]
FP = ["ttl_fwd_mean", "fwd_init_win", "bwd_init_win"]
X = d[[c for c in d.columns if c not in META]].astype(float)
for p_ in ["tcp", "udp", "icmp", "arp"]:
    X[f"proto_{p_}"] = (d.proto == p_).astype(float)
for s_ in sorted(d.service.unique()):
    X[f"svc_{s_}"] = (d.service == s_).astype(float)
ctx = json.load(open(C / "e1" / "meta.json")).get("dropped_context", [])
X = X.drop(columns=[c for c in ctx if c in X.columns])
X = X.loc[:, X.nunique() > 1]
key = X.round(9).assign(a=d.cap_label.values, b=d.label.values)
keep = ~key.duplicated().values
X, d = X[keep], d[keep]
print("records", len(d), "| label agreement capture vs corrected:", float((d.cap_label == d.label).mean()))
print(pd.crosstab(d.cap_label, d.label).to_string())
res.append(dict(part="A", kind="crosstab", table=pd.crosstab(d.cap_label, d.label).to_dict()))

for fp in [True, False]:
    cols = [c for c in X.columns if fp or c not in FP]
    Xa = np.sign(X[cols].values) * np.log1p(np.abs(X[cols].values))
    for lab in ["capture", "corrected"]:
        y = (d.cap_label if lab == "capture" else d.label).values
        ycor = d.label.values
        # random split, as in published evaluations
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        r = fit_eval(Xa[tr], y[tr], Xa[te], y[te], ycor[te] if lab == "capture" else None)
        r.update(part="A", labels=lab, fingerprints=fp, split="random")
        res.append(r)
        print(f"A {lab:9s} fp={fp!s:5s} random    macroF1={r['macro_f1']:.3f}"
              + (f" vs corrected {r['vs_corrected_macro_f1']:.3f}" if lab == "capture" else ""), flush=True)
        for mth in sorted(d.cap_month.unique()):
            te = np.where(d.cap_month.values == mth)[0]; tr = np.where(d.cap_month.values != mth)[0]
            r = fit_eval(Xa[tr], y[tr], Xa[te], y[te], ycor[te] if lab == "capture" else None)
            r.update(part="A", labels=lab, fingerprints=fp, split=f"month {mth}")
            res.append(r)
            print(f"A {lab:9s} fp={fp!s:5s} {mth}   macroF1={r['macro_f1']:.3f}"
                  + (f" vs corrected {r['vs_corrected_macro_f1']:.3f}" if lab == "capture" else ""), flush=True)
        json.dump(res, open(OUT / f"e1_ff_audit{TAG}.json", "w"), indent=1)

# ------------------------------------------------------------------ B. published flow table
if os.environ.get("SKIP_B"):
    print("done"); sys.exit(0)
pub = pd.read_csv(PUB, low_memory=False)
ID = ["id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "local_orig", "local_resp", "tunnel_parents", "history",
      "traffic", "is_attack"]
FPP = ["fwd_init_window_size", "bwd_init_window_size", "fwd_last_window_size", "bwd_last_window_size"]
Xp = pub.drop(columns=ID)
for c in ["duration", "orig_bytes", "resp_bytes"]:
    Xp[c] = pd.to_numeric(Xp[c].replace("-", np.nan), errors="coerce")
Xp = pd.get_dummies(Xp, columns=["proto", "service", "conn_state"], dtype=float).fillna(0)
yp = pub.traffic.replace({"Normal": "benign"}).values
for fp in [True, False]:
    Xq = Xp if fp else Xp.drop(columns=FPP)
    tr, te = train_test_split(np.arange(len(yp)), test_size=0.2, stratify=yp, random_state=SEED)
    r = fit_eval(Xq.values[tr], yp[tr], Xq.values[te], yp[te])
    r.update(part="B", labels="published", fingerprints=fp, split="random")
    res.append(r)
    print(f"B published fp={fp!s:5s} random macroF1={r['macro_f1']:.3f} recall="
          + str({k: round(v, 3) for k, v in r["recall"].items()}), flush=True)
json.dump(res, open(OUT / f"e1_ff_audit{TAG}.json", "w"), indent=1)
print("done")
