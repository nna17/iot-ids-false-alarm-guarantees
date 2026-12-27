"""quick stability check of the audit classifier on one condition (corrected labels, fingerprints kept)"""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
C = Path("cache/farmflow")
d = pd.read_pickle(C / "flows_labelled.pkl"); d = d[d.label != "excluded"].copy()
d["cap_label"] = d.capture_class.replace({"Normal": "benign"})
META = ["t_start","t_end","proto","src_mac","dst_mac","src","dst","src_port","dst_port","service","capture_class","month","label","reason","cap_label"]
X = d[[c for c in d.columns if c not in META]].astype(float)
for p_ in ["tcp","udp","icmp","arp"]: X[f"proto_{p_}"] = (d.proto == p_).astype(float)
for s_ in sorted(d.service.unique()): X[f"svc_{s_}"] = (d.service == s_).astype(float)
X = X.loc[:, X.nunique() > 1]
key = X.round(9).assign(a=d.cap_label.values, b=d.label.values); keep = ~key.duplicated().values
X, d = X[keep], d[keep]
Xa = np.sign(X.values) * np.log1p(np.abs(X.values))
for lab in ["corrected", "capture"]:
    y = (d.label if lab == "corrected" else d.cap_label).values
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
    for name, m in [("lgbm lr0.05 leaves31 mcs50 bal", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, class_weight="balanced", verbose=-1, n_jobs=8)),
                    ("lgbm lr0.05 leaves31 mcs50 none", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, verbose=-1, n_jobs=8)),
                    ("rf 100 balanced", RandomForestClassifier(n_estimators=100, n_jobs=16, class_weight="balanced", random_state=0))]:
        m.fit(Xa[tr], y[tr]); p = m.predict(Xa[te])
        print(lab, name, "macroF1", round(f1_score(y[te], p, average="macro"), 3), flush=True)
