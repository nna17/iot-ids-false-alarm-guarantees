"""E1: detection under shift. Random stratified partitions vs group-disjoint partitions (devices for
CICIIoT2025). Every model gets the same random-search budget, tuned on an inner validation split of the
same kind as the outer split (random inside random, group-disjoint inside group-disjoint).

usage: python e1_shift.py cache/ciciiot2025 label2 out_dir [models]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

CACHE, LEVEL, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
MODELS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["lgbm", "xgb", "rf", "mlp"]
BUDGET, SEED = 10, 0
FOLDS = int(__import__('os').environ.get('FOLDS', 5))
OUT.mkdir(parents=True, exist_ok=True)

z = np.load(CACHE / "data.npz", allow_pickle=False)
X = z["X"]
X = np.sign(X) * np.log1p(np.abs(X))          # monotone; trees unaffected, helps the MLP
le = LabelEncoder()
y = le.fit_transform(z[LEVEL])
groups = z["device"]
classes = list(le.classes_)
BEN = classes.index("benign")
K = len(classes)
rng = np.random.default_rng(SEED)


def sample_params(name, r):
    if name == "lgbm":
        return dict(num_leaves=int(r.choice([15, 31, 63, 127])), learning_rate=float(r.choice([0.05, 0.1])),
                    min_child_samples=int(r.choice([10, 20, 50])), colsample_bytree=float(r.choice([0.6, 0.8, 1.0])),
                    reg_lambda=float(r.choice([0, 1, 5])))
    if name == "xgb":
        return dict(max_depth=int(r.choice([4, 6, 8, 10])), learning_rate=float(r.choice([0.05, 0.1])),
                    min_child_weight=float(r.choice([1, 5, 10])), colsample_bytree=float(r.choice([0.6, 0.8, 1.0])),
                    reg_lambda=float(r.choice([0, 1, 5])))
    if name == "rf":
        return dict(max_depth=[None, 20, 40][r.integers(3)], min_samples_leaf=int(r.choice([1, 2, 5])),
                    max_features=float(r.choice([0.2, 0.4, 0.7])))
    if name == "mlp":
        return dict(width=int(r.choice([128, 256, 512])), depth=int(r.choice([2, 3])), dropout=float(r.choice([0, 0.1, 0.3])),
                    lr=float(r.choice([1e-3, 3e-3])), wd=float(r.choice([0, 1e-4])))


def class_weights(yt):
    cnt = np.bincount(yt, minlength=K).astype(float)
    w = np.where(cnt > 0, len(yt) / (K * np.maximum(cnt, 1)), 0.0)
    return w[yt]


def fit(name, p, Xt, yt, Xv, yv):
    sw = class_weights(yt)
    # group-disjoint splits can leave a class out of training: early stopping uses only classes seen in training
    kv = np.isin(yv, np.unique(yt))
    Xv, yv = Xv[kv], yv[kv]
    if name == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=2000, objective="multiclass", verbose=-1, n_jobs=8, **p)
        m.fit(Xt, yt, sample_weight=sw, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        def pr(A):
            P = np.zeros((len(A), K)); P[:, m.classes_] = m.predict_proba(A); return P
        return pr
    if name == "xgb":
        import xgboost as xgb
        # xgboost needs consecutive labels: encode the classes present in training, map probabilities back
        pres = np.unique(yt)
        enc = {c: i for i, c in enumerate(pres)}
        m = xgb.XGBClassifier(n_estimators=2000, objective="multi:softprob", tree_method="hist",
                              device="cuda", early_stopping_rounds=50, eval_metric="mlogloss", **p)
        m.fit(Xt, np.vectorize(enc.get)(yt), sample_weight=sw,
              eval_set=[(Xv, np.vectorize(enc.get)(yv))], verbose=False)
        def pr(A):
            P = np.zeros((len(A), K)); P[:, pres] = m.predict_proba(A); return P
        return pr
    if name == "rf":
        m = RandomForestClassifier(n_estimators=300, n_jobs=16, class_weight="balanced", random_state=SEED, **p)
        m.fit(Xt, yt)
        def pr(A):
            P = np.zeros((len(A), K)); P[:, m.classes_] = m.predict_proba(A); return P
        return pr
    if name == "mlp":
        return fit_mlp(p, Xt, yt, Xv, yv)


def fit_mlp(p, Xt, yt, Xv, yv):
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    T = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=dev)
    layers, d = [], Xt.shape[1]
    for _ in range(p["depth"]):
        layers += [nn.Linear(d, p["width"]), nn.ReLU(), nn.Dropout(p["dropout"])]; d = p["width"]
    net = nn.Sequential(*layers, nn.Linear(d, K)).to(dev)
    cnt = np.bincount(yt, minlength=K).astype(float)
    w = torch.tensor(np.where(cnt > 0, len(yt) / (K * np.maximum(cnt, 1)), 0.0), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    lossf = nn.CrossEntropyLoss(weight=w)
    xt, ytt, xv = T(Xt), torch.tensor(yt, device=dev), T(Xv)
    best, best_state, bad = -1, None, 0
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for ep in range(200):
        net.train()
        for idx in torch.randperm(len(xt), generator=g).split(1024):
            opt.zero_grad(); lossf(net(xt[idx]), ytt[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            f = f1_score(yv, net(xv).argmax(1).cpu().numpy(), average="macro", labels=np.unique(yv))
        if f > best + 1e-4:
            best, bad, best_state = f, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    net.load_state_dict(best_state); net.eval()
    def pr(A):
        with torch.no_grad():
            return torch.softmax(net(T(A)), 1).cpu().numpy()
    return pr


def metrics(yt, P):
    pred = P.argmax(1)
    present = np.unique(yt)
    rec = recall_score(yt, pred, labels=present, average=None, zero_division=0)
    ben = yt == BEN
    # confusion matrix over all classes, so macro-F1 can be recomputed on any common class set
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yt, pred, labels=list(range(K)))
    return dict(macro_f1=float(f1_score(yt, pred, labels=present, average="macro", zero_division=0)),
                classes_evaluated=[classes[c] for c in present], confusion=cm.tolist(),
                recall={classes[c]: float(r) for c, r in zip(present, rec)},
                benign_fpr=float((pred[ben] != BEN).mean()) if ben.any() else None,
                attack_detect=float((pred[~ben] != BEN).mean()) if (~ben).any() else None)


def outer_splits(scheme):
    if scheme == "random":
        for k, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y)):
            yield k, tr, te
    else:
        for k, (tr, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, groups)):
            yield k, tr, te


def inner_split(scheme, tr):
    if scheme == "random":
        a, b = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=SEED)
    else:
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(tr, groups=groups[tr]))
        a, b = tr[a], tr[b]
    return a, b


import os
SCHEMES = os.environ.get("SCHEMES", "random,group").split(",")
ONLY = {int(f) for f in os.environ["ONLY"].split(",")} if os.environ.get("ONLY") else None   # rerun selected folds
TAG = os.environ.get("TAG", "")

results = []
for scheme in SCHEMES:
    for k, tr, te in outer_splits(scheme):
        if ONLY is not None and k not in ONLY:
            continue
        a, b = inner_split(scheme, tr)
        for name in MODELS:
            r = np.random.default_rng(SEED + 1000 * k)
            t0, best = time.time(), None
            for _ in range(BUDGET):
                p = sample_params(name, r)
                f = fit(name, p, X[a], y[a], X[b], y[b])
                s = metrics(y[b], f(X[b]))["macro_f1"]
                if best is None or s > best[0]:
                    best = (s, p)
            f = fit(name, best[1], X[a], y[a], X[b], y[b])
            m = metrics(y[te], f(X[te]))
            m.update(scheme=scheme, fold=k, model=name, params=best[1], val_f1=best[0], secs=time.time() - t0,
                     test_devices=sorted(set(groups[te])) if scheme == "group" else None)
            results.append(m)
            print(f"{scheme:6s} fold {k} {name:5s} macroF1={m['macro_f1']:.3f} benFPR={m['benign_fpr']:.4f} "
                  f"detect={m['attack_detect']:.3f} ({m['secs']:.0f}s)", flush=True)
            json.dump(results, open(OUT / f"e1_{CACHE.name}_{LEVEL}{TAG}.json", "w"), indent=1)
