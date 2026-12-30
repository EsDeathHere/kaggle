"""Fold-1 LightGBM param sweep + HGB timing."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv")
y = (tr.pop("attrition") == "Yes").astype(int).to_numpy()
tr = tr.drop(columns="id")
cats = [c for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c]) or tr[c].dtype == bool]
for c in cats:
    tr[c] = tr[c].astype(str).astype("category")
skf = StratifiedKFold(5, shuffle=True, random_state=42)
tr_idx, va_idx = next(skf.split(tr, y))
B = dict(objective="binary", metric="auc", learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=42, num_threads=12)
grid = {
    "nl7_mcs200": dict(num_leaves=7, min_child_samples=200),
    "nl15_mcs500": dict(num_leaves=15, min_child_samples=500),
    "d3": dict(num_leaves=8, max_depth=3, min_child_samples=200),
    "d2": dict(num_leaves=4, max_depth=2, min_child_samples=200),
    "nl15_ff05_l2_10": dict(num_leaves=15, min_child_samples=300, feature_fraction=0.5, lambda_l2=10),
    "nl31_mcs1000_cat": dict(num_leaves=31, min_child_samples=1000, cat_smooth=50, min_data_per_group=500, lambda_l2=10),
}
sel = sys.argv[1:] or list(grid)
d = lgb.Dataset(tr.iloc[tr_idx], y[tr_idx], free_raw_data=False)
v = lgb.Dataset(tr.iloc[va_idx], y[va_idx], reference=d)
for k in sel:
    if k == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        t = time.time()
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=3000, max_leaf_nodes=15, min_samples_leaf=200,
                                           l2_regularization=1.0, categorical_features="from_dtype", early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=100, scoring="roc_auc", random_state=42)
        m.fit(tr.iloc[tr_idx], y[tr_idx])
        print(f"hgb auc={roc_auc_score(y[va_idx], m.predict_proba(tr.iloc[va_idx])[:,1]):.5f} it={m.n_iter_} {time.time()-t:.0f}s", flush=True)
        continue
    t = time.time()
    m = lgb.train({**B, **grid[k]}, d, 10000, valid_sets=[v], callbacks=[lgb.early_stopping(200, verbose=False)])
    s = roc_auc_score(y[va_idx], m.predict(tr.iloc[va_idx], num_iteration=m.best_iteration))
    print(f"{k:22s} auc={s:.5f} it={m.best_iteration} {time.time()-t:.0f}s", flush=True)
