"""Diagnose the high benign false-alarm rate when August is held out on Farm-Flow: train on Sep+Oct,
predict August benign records, break the false alarms down by protocol, service, source host, and predicted class."""
import json
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np

C = Path("cache/farmflow/e1")
z = np.load(C / "data.npz")
feat = json.load(open(C / "meta.json"))["features"]
X = np.sign(z["X"]) * np.log1p(np.abs(z["X"]))
y, mon, ent = z["label2"], z["device"], z["entity"]
classes = sorted(set(y))
yi = np.array([classes.index(v) for v in y])
tr, te = mon != "2022-08", mon == "2022-08"
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8,
                       class_weight="balanced").fit(X[tr], yi[tr])
pred = np.array(classes)[m.classes_[m.predict_proba(X[te]).argmax(1)]]
ben = y[te] == "benign"
fa = ben & (pred != "benign")
print("August benign:", ben.sum(), "false alarms:", fa.sum(), f"({fa.sum() / ben.sum():.2f})")
print("predicted class of false alarms:", Counter(pred[fa]).most_common())

Xa = z["X"][te]
def onehot(prefix, mask):
    cols = [i for i, f in enumerate(feat) if f.startswith(prefix)]
    return Counter(feat[cols[np.argmax(r)]] if r.max() > 0 else "none" for r in Xa[mask][:, cols])
print("benign false alarms by proto:", onehot("proto_", fa).most_common())
print("benign false alarms by service:", onehot("svc_", fa).most_common(8))
print("benign correct by service:", onehot("svc_", ben & ~fa).most_common(8))
print("benign false alarms by source host:", Counter(ent[te][fa]).most_common(6))
print("benign correct by source host:", Counter(ent[te][ben & ~fa]).most_common(6))
# are these source hosts seen as benign in the training months?
trb = Counter(ent[tr & (y == "benign")])
print("training benign records of those hosts:", {h: trb.get(h, 0) for h, _ in Counter(ent[te][fa]).most_common(6)})
print("months per class:", {c: sorted(set(mon[y == c])) for c in classes})
