"""E8: random versus time-ordered evaluation on Smart-Farm-IDS (Ileri, JAISE 2025; CC BY 4.0).
172,800 sensor records of one smart-farm testbed, 1 Hz over 48 contiguous hours; binary label (Normal / Attack).
Row order is the capture order (the two hours after the first midnight carry the date 14.6 instead of 15.6).
Protocols: random stratified 5-fold CV (as in the dataset paper); blocked 4-fold CV on contiguous 12-h blocks;
forward splits (train on the first h hours, test on the rest, h = 12, 24, 36); day 2 -> day 1.
Models: LightGBM, random forest, MLP (standardised inputs). Seeds 0-4.
usage: python e8_smartfarm_temporal.py ../data/smart_farm_ids/Smart-Farm-IDS.csv results"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
OUT = Path(sys.argv[2])
for c in ["WaterPumpToTank", "WaterPumpFromTank"]: df[c] = (df[c] == "Active").astype(int)
df["Light"] = (df["Light"] == "On").astype(int)
X = df.drop(columns=["Timestamp", "Class"]).values.astype(float)
y = (df.Class != "Normal").values.astype(int)
n, H = len(y), 3600
idx = np.arange(n)
MODELS = {
    "lightgbm": lambda s: lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, subsample=0.8,
                                             subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1, n_jobs=8),
    "random_forest": lambda s: RandomForestClassifier(n_estimators=200, n_jobs=16, random_state=s),
    "mlp": lambda s: make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=60, early_stopping=True,
                                                                     random_state=s)),
}
def protocols(seed):
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        yield "random 5-fold", a, b
    blk = idx // (12 * H)
    for k in range(4):
        yield "blocked 4-fold (12 h)", idx[blk != k], idx[blk == k]
    for h in (12, 24, 36):
        yield f"forward: first {h} h", idx[: h * H], idx[h * H:]
    yield "day 2 -> day 1", idx[24 * H:], idx[: 24 * H]
res = []
for seed in range(5):
    for mname, mk in MODELS.items():
        for proto, a, b in protocols(seed):
            m = mk(seed).fit(X[a], y[a])
            p = m.predict_proba(X[b])[:, 1]; yh = (p >= 0.5).astype(int)
            res.append(dict(seed=seed, model=mname, protocol=proto, acc=accuracy_score(y[b], yh),
                            macro_f1=f1_score(y[b], yh, average="macro"), auc=roc_auc_score(y[b], p),
                            benign_alarm=float(yh[y[b] == 0].mean()), recall=float(yh[y[b] == 1].mean())))
        print(seed, mname, flush=True)
json.dump(res, open(OUT / "e8_smartfarm_temporal.json", "w"))
r = pd.DataFrame(res).groupby(["model", "protocol", "seed"]).mean(numeric_only=True).reset_index()
g = r.groupby(["model", "protocol"])[["acc", "macro_f1", "auc", "benign_alarm", "recall"]].agg(["mean", "min", "max"])
pd.set_option("display.width", 250)
print(g.round(3).to_string())
# drift of benign readings between the two days, same hour of day
h = (idx // H) % 24; d = idx // (24 * H)
bn = df[y == 0].assign(h=h[y == 0], d=d[y == 0])
for c in ["WaterLevel", "WaterTemperature", "Temperature", "Tds", "SoilHumidity1", "SoilHumidity2"]:
    t = bn.groupby(["d", "h"])[c].mean().unstack(0)
    print(f"{c}: mean |day1-day2| at same hour {float((t[0]-t[1]).abs().mean()):.2f}, benign std {bn[c].std():.2f}")
