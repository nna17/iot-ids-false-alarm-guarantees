"""Assemble the reproducibility package: code, corrected Farm-Flow labels, and the exact partitions.
usage: python build_release.py ../release"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

OUT = Path(sys.argv[1])
HERE = Path(__file__).parent
for sub in ["code", "labels", "partitions", "results"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ---- code (current versions only)
CODE = ["ff_inventory.py", "ff_extract.py", "ff_label.py", "ff_cache.py", "d2_ciciiot2025_audit.py",
        "e1_shift.py", "ff_audit.py", "e2_conformal.py", "e3_recal.py", "e3_ablation.py", "e3_monitor.py",
        "e3_monitor_matched.py", "e4_alerts.py", "summarize_ablation.py", "summarize_prospective.py", "e5_group_calib.py", "make_group_table.py", "e5b_group_tolerance.py", "make_tol_table.py", "make_tradeoff_fig.py", "e5c_simulation.py", "make_sim_table.py", "e5c_corr.py", "e5d_sim_recal.py", "make_results.py", "make_figures.py",
        "build_release.py"]
for f in CODE:
    shutil.copy2(HERE / f, OUT / "code" / f)

# ---- corrected Farm-Flow labels, one row per re-extracted connection-minute record
d = pd.read_pickle(HERE / "cache/farmflow/flows_labelled.pkl")
keys = ["t_start", "t_end", "proto", "src_mac", "dst_mac", "src", "dst", "src_port", "dst_port", "service",
        "capture_class", "month", "label", "reason"]
lab = d[keys].copy()
lab["published_capture_label"] = lab.capture_class
lab.to_csv(OUT / "labels/farmflow_corrected_labels.csv.gz", index=False, compression="gzip")
summary = pd.crosstab([d.capture_class, d.month], d.label)
summary.to_csv(OUT / "labels/farmflow_label_summary.csv")

# ---- partitions
z = np.load(HERE / "cache/ciciiot2025/data.npz", allow_pickle=True)
dev, cat = z["device"], z["label2"]
rows = []
for k, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(dev)), cat, dev)):
    rows += [dict(device=str(x), held_out_fold=k) for x in np.unique(dev[te])]
pd.DataFrame(rows).sort_values(["held_out_fold", "device"]).to_csv(OUT / "partitions/ciciiot2025_device_folds.csv",
                                                                    index=False)
zf = np.load(HERE / "cache/farmflow/e1/data.npz", allow_pickle=True)
grp = zf["device"]
rows = []
for k, (tr, te) in enumerate(GroupKFold(3, shuffle=True, random_state=0).split(np.zeros(len(grp)), zf["label2"], grp)):
    rows += [dict(month=str(x), held_out_fold=k) for x in np.unique(grp[te])]
pd.DataFrame(rows).to_csv(OUT / "partitions/farmflow_month_folds.csv", index=False)

# ---- result files behind the tables and figures
for f in sorted((HERE / "results").glob("*.json")):
    shutil.copy2(f, OUT / "results" / f.name)
print("written", OUT)
