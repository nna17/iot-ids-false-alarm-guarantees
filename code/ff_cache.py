"""Farm-Flow labelled flows -> feature cache in the format used by e1/e2 (data.npz with X, label2, device, t)
plus the shortcut audit. 'device' holds the partition group: the capture month read from the timestamps.
Excluded flows are dropped; identifiers (IPs, MACs, ports, times) are metadata only.

usage: python ff_cache.py cache/farmflow"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

C = Path(sys.argv[1])
d = pd.read_pickle(C / "flows_labelled.pkl")
d = d[d.label != "excluded"].copy()
d["cap_month"] = pd.to_datetime(d.t_start, unit="s", utc=True).dt.strftime("%Y-%m")

META = ["t_start", "t_end", "proto", "src_mac", "dst_mac", "src", "dst", "src_port", "dst_port", "service",
        "capture_class", "month", "label", "reason", "cap_month"]
FP = ["ttl_fwd_mean", "fwd_init_win", "bwd_init_win"]     # host fingerprints: identify the sender, not the behaviour
num = [c for c in d.columns if c not in META + FP]
X = d[num].astype(float)
for p in ["tcp", "udp", "icmp", "arp"]:
    X[f"proto_{p}"] = (d.proto == p).astype(float)
for s in sorted(d.service.unique()):
    X[f"svc_{s}"] = (d.service == s).astype(float)
X = X.loc[:, X.nunique() > 1]

y = (d.label != "benign").astype(int).values
aud = sorted(((c, max(a, 1 - a)) for c in X.columns for a in [roc_auc_score(y, X[c].values)]), key=lambda r: -r[1])
print("single-feature AUC benign vs attack (top 10):")
for c, a in aud[:10]:
    print(f"  {c:20s} {a:.3f}")
# capture context inside benign: does a feature reveal the capture month?
b = d.label == "benign"
ctx = []
for mth in sorted(d.cap_month[b].unique()):
    yy = (d.cap_month[b] == mth).astype(int).values
    for c in X.columns:
        v = X.loc[b, c].values
        if np.unique(v).size > 1:
            a = roc_auc_score(yy, v); ctx.append((mth, c, max(a, 1 - a)))
ctx.sort(key=lambda r: -r[2])
print("single-feature AUC, benign capture month one-vs-rest (top 8):")
for m, c, a in ctx[:8]:
    print(f"  {m} {c:20s} {a:.3f}")
drop = sorted({c for _, c, a in ctx if a > 0.99})
print("dropped (capture context, AUC > 0.99):", drop)
X = X.drop(columns=drop)

key = X.round(9)
dup = key.duplicated()
conf = key.assign(y=d.label.values).groupby(list(X.columns))["y"].transform("nunique").values > 1
print("duplicates by label:", d.assign(dup=dup.values).groupby("label")["dup"].mean().round(3).to_dict(),
      "conflicting:", int(conf.sum()))
keep = ~dup.values & ~conf
out = C / "e1"
out.mkdir(exist_ok=True)
np.savez_compressed(out / "data.npz", X=X[keep].astype(np.float32).values, label2=d.label.values[keep].astype(str),
                    device=d.cap_month.values[keep].astype(str), t=(d.t_start.values[keep] * 1000).astype(np.int64),
                    entity=d.src_mac.values[keep].astype(str))
json.dump({"features": list(X.columns), "dropped_context": drop}, open(out / "meta.json", "w"), indent=1)
print("saved", int(keep.sum()), "rows,", X.shape[1], "features")
print(pd.crosstab(d.label.values[keep], d.cap_month.values[keep]).to_string())
