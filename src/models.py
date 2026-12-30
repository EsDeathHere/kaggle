"""Model zoo for the ensemble: one small wrapper per library with a shared API.

Each wrapper exposes `fit(X, y, X_valid, y_valid)` (early stopping on the
validation fold, same as the baseline LightGBM) and `predict(X)` returning
positive-class probabilities. XGBoost and CatBoost are optional: they are only
offered when importable, and asking for them otherwise logs a warning and skips.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config

logger = logging.getLogger(__name__)


def is_available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


@dataclass
class FoldArtifacts:
    """Everything one CV fold contributes to the served ensemble.

    Lives here (not in src.train_ensemble) so pickled bundles reference an
    importable module even when training runs as `python -m src.train_ensemble`.
    """

    target_encoder: object
    models: dict[str, object]


@dataclass
class LGBModel:
    params: dict
    num_boost_round: int = config.NUM_BOOST_ROUND
    early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS
    booster: lgb.Booster | None = None
    best_iteration: int | None = None

    def fit(self, X, y, X_valid, y_valid) -> LGBModel:
        dtrain = lgb.Dataset(X, y)
        dvalid = lgb.Dataset(X_valid, y_valid, reference=dtrain)
        self.booster = lgb.train(
            {"objective": "binary", "metric": "auc", "verbosity": -1, **self.params},
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        self.best_iteration = int(self.booster.best_iteration or self.num_boost_round)
        return self

    def predict(self, X) -> np.ndarray:
        return self.booster.predict(X, num_iteration=self.best_iteration)

    def importance(self) -> dict[str, float]:
        gains = self.booster.feature_importance(importance_type="gain")
        return dict(zip(self.booster.feature_name(), map(float, gains)))


@dataclass
class HGBModel:
    params: dict
    max_iter: int = config.NUM_BOOST_ROUND
    early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS
    estimator: HistGradientBoostingClassifier | None = None
    best_iteration: int | None = None

    def fit(self, X, y, X_valid, y_valid) -> HGBModel:
        self.estimator = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            early_stopping=True,
            n_iter_no_change=self.early_stopping_rounds,
            categorical_features="from_dtype",
            **self.params,
        )
        self.estimator.fit(X, y, X_val=X_valid, y_val=y_valid)
        self.best_iteration = int(self.estimator.n_iter_)
        return self

    def predict(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]


@dataclass
class XGBModel:
    params: dict
    num_boost_round: int = config.NUM_BOOST_ROUND
    early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS
    booster: object | None = None
    best_iteration: int | None = None

    def fit(self, X, y, X_valid, y_valid) -> XGBModel:
        import xgboost as xgb

        dtrain = xgb.DMatrix(X, y, enable_categorical=True)
        dvalid = xgb.DMatrix(X_valid, y_valid, enable_categorical=True)
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", **self.params}
        self.booster = xgb.train(
            params,
            dtrain,
            num_boost_round=self.num_boost_round,
            evals=[(dvalid, "valid")],
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=False,
        )
        self.best_iteration = int(self.booster.best_iteration) + 1
        return self

    def predict(self, X) -> np.ndarray:
        import xgboost as xgb

        dmat = xgb.DMatrix(X, enable_categorical=True)
        return self.booster.predict(dmat, iteration_range=(0, self.best_iteration))


@dataclass
class CatModel:
    params: dict
    iterations: int = config.NUM_BOOST_ROUND
    early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS
    estimator: object | None = None
    best_iteration: int | None = None
    cat_cols: list[str] = field(default_factory=list)

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        # CatBoost wants string categories without NaN.
        X = X.copy()
        for c in self.cat_cols:
            X[c] = X[c].astype("string").fillna("__nan__").astype(str)
        return X

    def fit(self, X, y, X_valid, y_valid) -> CatModel:
        from catboost import CatBoostClassifier

        self.cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.estimator = CatBoostClassifier(
            iterations=self.iterations,
            eval_metric="AUC",
            early_stopping_rounds=self.early_stopping_rounds,
            cat_features=self.cat_cols,
            verbose=False,
            **self.params,
        )
        self.estimator.fit(self._prep(X), y, eval_set=(self._prep(X_valid), y_valid), use_best_model=True)
        self.best_iteration = int(self.estimator.get_best_iteration()) + 1
        return self

    def predict(self, X) -> np.ndarray:
        return self.estimator.predict_proba(self._prep(X))[:, 1]


# Named configurations. Fold-1 screening on the real data showed that shallow
# trees beat the baseline's 31 leaves (depth 2: +0.0007 AUC), so the tuned
# LightGBM variants are deliberately low-depth.
_SHARED_LGB = {"bagging_fraction": 0.8, "bagging_freq": 1, "n_jobs": -1}
MODEL_SPECS: dict[str, tuple[type, dict]] = {
    "lgb_d2": (LGBModel, {**_SHARED_LGB, "learning_rate": 0.05, "num_leaves": 4, "max_depth": 2,
                          "min_child_samples": 200, "feature_fraction": 0.5, "lambda_l2": 1.0}),
    "lgb_nl7": (LGBModel, {**_SHARED_LGB, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 300,
                           "feature_fraction": 0.5, "lambda_l2": 10.0}),
    "lgb_base": (LGBModel, {**config.LGB_PARAMS}),
    "hgb": (HGBModel, {"learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 200,
                       "l2_regularization": 1.0, "max_features": 0.7}),
    "xgb": (XGBModel, {"eta": 0.05, "max_depth": 2, "min_child_weight": 20, "subsample": 0.8,
                       "colsample_bytree": 0.5, "lambda": 1.0, "nthread": -1}),
    "cat": (CatModel, {"learning_rate": 0.08, "depth": 4, "l2_leaf_reg": 3.0, "thread_count": -1}),
}
OPTIONAL_DEPS = {"xgb": "xgboost", "cat": "catboost"}
DEFAULT_MODELS = ("lgb_d2", "lgb_nl7", "lgb_base", "hgb", "xgb", "cat")


def resolve_models(names: list[str] | tuple[str, ...]) -> list[str]:
    """Keep known, installed models; always include at least one LightGBM."""
    out: list[str] = []
    for name in names:
        if name not in MODEL_SPECS:
            raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODEL_SPECS)}")
        dep = OPTIONAL_DEPS.get(name)
        if dep and not is_available(dep):
            logger.warning("Skipping '%s': %s is not installed", name, dep)
            continue
        if name not in out:
            out.append(name)
    if not any(MODEL_SPECS[n][0] is LGBModel for n in out):
        out.insert(0, "lgb_d2")
    return out


def make_model(name: str, seed: int, *, num_rounds: int | None = None, early_stopping: int | None = None):
    cls, params = MODEL_SPECS[name]
    params = dict(params)
    if cls is LGBModel:
        params["seed"] = seed
    elif cls is HGBModel:
        params["random_state"] = seed
    elif cls is XGBModel:
        params["seed"] = seed
    elif cls is CatModel:
        params["random_seed"] = seed
    kwargs = {}
    if num_rounds is not None:
        kwargs[{LGBModel: "num_boost_round", XGBModel: "num_boost_round",
                HGBModel: "max_iter", CatModel: "iterations"}[cls]] = num_rounds
    if early_stopping is not None:
        kwargs["early_stopping_rounds"] = early_stopping
    return cls(params=params, **kwargs)
