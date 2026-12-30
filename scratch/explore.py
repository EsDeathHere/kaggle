"""Quick fold-1 feature experiments (lr=0.1) on the official split."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv")
y = (tr.pop("attrition") == "Yes").astype(int).to_numpy()
tr = tr.drop(columns="id")
cats = [c for c in tr.columns if tr[c].dtype == object or str(tr[c].dtype) in ("str", "string", "bool")]
nums = [c for c in tr.columns if c not in cats]
for c in cats:
    tr[c] = tr[c].astype(str).astype("category")
skf = StratifiedKFold(5, shuffle=True, random_state=42)
tr_idx, va_idx = next(skf.split(tr, y))
P = dict(objective="binary", metric="auc", learning_rate=0.1, num_leaves=31, min_child_samples=40,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=42)


def run(name, X, params=None):
    t = time.time()
    p = {**P, **(params or {})}
    d = lgb.Dataset(X.iloc[tr_idx], y[tr_idx]); v = lgb.Dataset(X.iloc[va_idx], y[va_idx], reference=d)
    m = lgb.train(p, d, 3000, valid_sets=[v], callbacks=[lgb.early_stopping(100, verbose=False)])
    s = roc_auc_score(y[va_idx], m.predict(X.iloc[va_idx], num_iteration=m.best_iteration))
    print(f"{name:40s} auc={s:.5f} it={m.best_iteration} n={X.shape[1]} {time.time()-t:.0f}s", flush=True)
    return m


def te_oof(col_vals, idx_fit, k=5, alpha=20):
    """OOF TE on fit rows (inner folds), full-fit mapping for other rows."""
    out = np.full(len(col_vals), np.nan)
    s = pd.Series(col_vals)
    prior = y[idx_fit].mean()
    inner = StratifiedKFold(k, shuffle=True, random_state=42)
    for a, b in inner.split(idx_fit, y[idx_fit]):
        ia, ib = idx_fit[a], idx_fit[b]
        g = pd.DataFrame({"k": s.iloc[ia].to_numpy(), "y": y[ia]}).groupby("k", observed=True)["y"].agg(["sum", "count"])
        enc = (g["sum"] + alpha * prior) / (g["count"] + alpha)
        out[ib] = s.iloc[ib].map(enc).astype(float).fillna(prior).to_numpy()
    g = pd.DataFrame({"k": s.iloc[idx_fit].to_numpy(), "y": y[idx_fit]}).groupby("k", observed=True)["y"].agg(["sum", "count"])
    enc = (g["sum"] + alpha * prior) / (g["count"] + alpha)
    rest = np.setdiff1d(np.arange(len(s)), idx_fit)
    out[rest] = s.iloc[rest].map(enc).astype(float).fillna(prior).to_numpy()
    return out


exp = sys.argv[1:] or ["base"]
X0 = tr.copy()
if "base" in exp:
    run("raw", X0)
if "freq" in exp:
    X = X0.copy()
    for c in tr.columns:
        X[f"fe_{c}"] = tr[c].map(tr[c].value_counts()).astype(float)
    run("raw+freq(all)", X)
if "numcat" in exp:
    X = X0.copy()
    for c in nums:
        if tr[c].nunique() <= 400:
            X[f"cat_{c}"] = tr[c].astype("category")
    run("raw+num-as-cat", X, dict(max_cat_to_onehot=4, cat_smooth=10, max_bin=255))
if "te" in exp:
    X = X0.copy()
    for c in cats + [c for c in nums if tr[c].nunique() <= 400]:
        X[f"te_{c}"] = te_oof(tr[c].astype(str).to_numpy(), tr_idx)
    run("raw+TE(cats+lowcard nums)", X)
if "grp" in exp:
    X = X0.copy()
    for g in ["job_role", "department", "work_mode", "job_level"]:
        for c in ["burnout_score", "engagement_score", "manager_support_score", "salary_hike_pct", "monthly_income", "overtime_hours_per_week"]:
            gm = tr.groupby(g, observed=True)[c].transform("mean")
            X[f"{c}_m_{g}"] = tr[c] - gm
    run("raw+group diffs", X)
if "inter" in exp:
    X = X0.copy()
    X["be_diff"] = tr.burnout_score - tr.engagement_score
    X["be_prod"] = tr.burnout_score * tr.engagement_score
    X["bm_diff"] = tr.burnout_score - tr.manager_support_score
    X["score_sum"] = tr.engagement_score + tr.manager_support_score + tr.work_life_balance_score - tr.burnout_score
    run("raw+interactions", X)
if "slow" in exp:
    run("raw lr0.03 nl63", X0, dict(learning_rate=0.05, num_leaves=15, min_child_samples=200))
if "lr" in exp:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    ct = ColumnTransformer([("n", StandardScaler(), nums), ("c", OneHotEncoder(handle_unknown="ignore"), cats)])
    m = make_pipeline(ct, LogisticRegression(max_iter=500, C=1.0))
    m.fit(tr.iloc[tr_idx], y[tr_idx])
    print("logreg auc", roc_auc_score(y[va_idx], m.predict_proba(tr.iloc[va_idx])[:, 1]))
