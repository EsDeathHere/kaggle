"""Fold-1: shallow LGB with/without engineered features; logreg w/ splines for diversity."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv")
y = (tr.pop("attrition") == "Yes").astype(int).to_numpy()
tr = tr.drop(columns="id")
cats = [c for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c]) or tr[c].dtype == bool]
nums = [c for c in tr.columns if c not in cats]
for c in cats:
    tr[c] = tr[c].astype(str).astype("category")
skf = StratifiedKFold(5, shuffle=True, random_state=42)
tr_idx, va_idx = next(skf.split(tr, y))
B = dict(objective="binary", metric="auc", learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=42, num_threads=12, min_child_samples=200)


def run(name, X, p):
    t = time.time()
    d = lgb.Dataset(X.iloc[tr_idx], y[tr_idx]); v = lgb.Dataset(X.iloc[va_idx], y[va_idx], reference=d)
    m = lgb.train({**B, **p}, d, 20000, valid_sets=[v], callbacks=[lgb.early_stopping(300, verbose=False)])
    pr = m.predict(X.iloc[va_idx], num_iteration=m.best_iteration)
    print(f"{name:30s} auc={roc_auc_score(y[va_idx], pr):.5f} it={m.best_iteration} {time.time()-t:.0f}s", flush=True)
    return pr


D2 = dict(num_leaves=4, max_depth=2)
D1 = dict(num_leaves=2, max_depth=1, learning_rate=0.1)
sel = sys.argv[1:]
preds = {}
if "d1" in sel:
    preds["d1"] = run("d1", tr, D1)
if "d2ff" in sel:
    preds["d2ff"] = run("d2 ff0.5", tr, {**D2, "feature_fraction": 0.5})
if "d2feat" in sel:
    X = tr.copy()
    for c in tr.columns:
        X[f"fe_{c}"] = tr[c].map(tr[c].value_counts()).astype(float)
    for g in ["job_role", "department"]:
        for c in ["burnout_score", "engagement_score", "manager_support_score", "salary_hike_pct"]:
            X[f"{c}_m_{g}"] = tr[c] - tr.groupby(g, observed=True)[c].transform("mean")
    preds["d2feat"] = run("d2 +freq+grp", X, D2)
if "spline" in sel:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    t = time.time()
    ct = ColumnTransformer([("n", SplineTransformer(n_knots=8, degree=3), nums), ("c", OneHotEncoder(handle_unknown="ignore"), cats)])
    m = make_pipeline(ct, LogisticRegression(max_iter=1000, C=1.0))
    m.fit(tr.iloc[tr_idx], y[tr_idx])
    preds["spline"] = m.predict_proba(tr.iloc[va_idx])[:, 1]
    print(f"spline-logreg auc={roc_auc_score(y[va_idx], preds['spline']):.5f} {time.time()-t:.0f}s", flush=True)
if len(preds) > 1:
    from scipy.stats import rankdata
    R = np.mean([rankdata(p) for p in preds.values()], axis=0)
    print("rank-avg all", round(roc_auc_score(y[va_idx], R), 5))
