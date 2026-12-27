"""CICIIoT2025 (DataSense) 1-s windows: load, remove identifiers, count empty windows and duplicates,
and run the shortcut audit (single-feature AUC benign vs attack; capture-context checks).
Writes a cleaned parquet-free cache (npz + json) for later experiments."""
import ast
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAW = Path(sys.argv[1])            # data2/raw/ciciiot2025
OUT = Path(sys.argv[2])            # experiments_ids/cache/ciciiot2025
OUT.mkdir(parents=True, exist_ok=True)

META = ["device_name", "device_mac", "label_full", "label1", "label2", "label3", "label4",
        "timestamp", "timestamp_start", "timestamp_end"]
LISTS = ["network_ips_all", "network_ips_dst", "network_ips_src", "network_macs_all", "network_macs_dst",
         "network_macs_src", "network_ports_all", "network_ports_dst", "network_ports_src",
         "network_protocols_all", "network_protocols_dst", "network_protocols_src", "log_data-types"]

df = pd.concat([pd.read_csv(RAW / "benign_samples_1sec.csv"), pd.read_csv(RAW / "attack_samples_1sec.csv")],
               ignore_index=True)
df["t"] = pd.to_datetime(df["timestamp_start"], utc=True, format="ISO8601")
print("rows", len(df), Counter(df["label1"]))

# ---- empty windows: no packet and no log message in the window
empty = (df["network_packets_all_count"] == 0) & (df["log_messages_count"] == 0)
print("\nempty windows by label2 (share):")
print(df.assign(empty=empty).groupby("label2")["empty"].agg(["size", "mean"]).round(3).to_string())
df = df[~empty].copy()

# ---- protocol multi-hot from the protocol list (behavioural, not an identifier)
protos = df["network_protocols_all"].map(lambda s: ast.literal_eval(s) if isinstance(s, str) else [])
top = [p for p, _ in Counter(p for ps in protos for p in ps).most_common(30)]
for p in top:
    df[f"proto_{p}"] = protos.map(lambda ps, p=p: int(p in ps))

# ---- subnets seen in benign vs attack (capture-context check, not a feature)
def subnets(s):
    try:
        return {".".join(ip.split(".")[:3]) for ip in ast.literal_eval(s)}
    except Exception:
        return set()
for lab in ["benign", "attack"]:
    c = Counter(n for v in df.loc[df.label1 == lab, "network_ips_all"] for n in subnets(v))
    print(f"\nsubnets {lab}:", c.most_common(8))

feat = [c for c in df.columns if c not in META + LISTS + ["t"]]
const = [c for c in feat if df[c].nunique() <= 1]
feat = [c for c in feat if c not in const]
# host fingerprints (OS-dependent TTL and TCP window): identify the sender, not the behaviour
fp = [c for c in feat if "ttl" in c or "window-size" in c]
feat = [c for c in feat if c not in fp]
print("host-fingerprint features dropped:", fp)
print("\nconstant features dropped:", const)

# ---- duplicates after identifier removal
key = df[feat].round(9)
dup = key.duplicated(keep="first")
conf = key.assign(y=df["label4"]).groupby(feat, dropna=False)["y"].transform("nunique") > 1
print("\nexact duplicates by label2 (share):")
print(df.assign(dup=dup).groupby("label2")["dup"].agg(["size", "mean"]).round(3).to_string())
print("rows with conflicting labels:", int(conf.sum()))

# ---- shortcut audit: single-feature AUC benign vs attack, and attack-capture-month AUC
y = (df["label1"] == "attack").astype(int).values
rows = []
for c in feat:
    x = df[c].astype(float).values
    auc = roc_auc_score(y, x)
    rows.append((c, max(auc, 1 - auc)))
aud = pd.DataFrame(rows, columns=["feature", "auc_benign_vs_attack"]).sort_values("auc_benign_vs_attack", ascending=False)
print("\nsingle-feature AUC, benign vs attack (top 15):")
print(aud.head(15).to_string(index=False))

# capture context inside the attack class: does a single feature reveal the month of capture?
att = df[df.label1 == "attack"]
m = (att["t"].dt.month <= 1).astype(int).values      # January vs later
ctx = []
for c in feat:
    x = att[c].astype(float).values
    if np.unique(x).size > 1:
        a = roc_auc_score(m, x)
        ctx.append((c, max(a, 1 - a)))
ctx = pd.DataFrame(ctx, columns=["feature", "auc_jan_vs_later"]).sort_values("auc_jan_vs_later", ascending=False)
print("\nsingle-feature AUC, attack captured in January vs later (top 8):")
print(ctx.head(8).to_string(index=False))

# ---- save cleaned data (duplicates and conflicting rows removed)
keep = ~dup & ~conf
d = df[keep]
np.savez_compressed(OUT / "data.npz", X=d[feat].astype(np.float32).values,
                    label2=d["label2"].values.astype(str), label4=d["label4"].values.astype(str),
                    device=d["device_name"].values.astype(str), t=d["t"].astype("int64").values // 10**6)
json.dump({"features": feat, "rows": int(len(d)), "dropped_constant": const,
           "audit_top": aud.head(20).values.tolist()}, open(OUT / "meta.json", "w"), indent=1)
print("\nsaved", len(d), "rows,", len(feat), "features")
print(d.groupby("label2").size().to_string())
