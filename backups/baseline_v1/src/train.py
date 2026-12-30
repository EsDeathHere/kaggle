"""5-fold StratifiedKFold LightGBM training, artifact export and submission.

    python -m src.train               # real Kaggle data in data/
    python -m src.train --synthetic   # end-to-end dry run on generated data
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config
from src.data_loader import load_data, summarize, validate_schema
from src.features import FeatureBuilder
from src.synthetic import make_synthetic_data

logger = logging.getLogger(__name__)


@dataclass
class CVResult:
    builder: FeatureBuilder
    models: list[lgb.Booster]
    fold_scores: list[float]
    best_iterations: list[int]
    oof_score: float
    oof_pred: np.ndarray
    test_pred: np.ndarray


def train_cv(
    train: pd.DataFrame,
    test: pd.DataFrame,
    n_folds: int = config.N_FOLDS,
    seed: int = config.SEED,
    params: dict | None = None,
    num_boost_round: int = config.NUM_BOOST_ROUND,
    early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS,
) -> CVResult:
    params = {**config.LGB_PARAMS, **(params or {}), "seed": seed}
    y = train[config.TARGET_COL].to_numpy()

    # The builder learns only unsupervised statistics (medians, category levels),
    # so fitting it once on all training rows does not leak the target.
    builder = FeatureBuilder().fit(train)
    X = builder.transform(train)
    X_test = builder.transform(test)

    oof = np.zeros(len(train))
    test_pred = np.zeros(len(test))
    models: list[lgb.Booster] = []
    fold_scores: list[float] = []
    best_iterations: list[int] = []

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        dtrain = lgb.Dataset(X.iloc[tr_idx], y[tr_idx])
        dvalid = lgb.Dataset(X.iloc[va_idx], y[va_idx], reference=dtrain)
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        best_it = model.best_iteration or num_boost_round
        oof[va_idx] = model.predict(X.iloc[va_idx], num_iteration=best_it)
        test_pred += model.predict(X_test, num_iteration=best_it) / n_folds

        score = roc_auc_score(y[va_idx], oof[va_idx])
        logger.info("Fold %d/%d  ROC AUC = %.5f  (best_iteration=%d)", fold, n_folds, score, best_it)
        models.append(model)
        fold_scores.append(float(score))
        best_iterations.append(int(best_it))

    oof_score = float(roc_auc_score(y, oof))
    logger.info(
        "OOF ROC AUC = %.5f  | fold mean = %.5f +/- %.5f",
        oof_score,
        np.mean(fold_scores),
        np.std(fold_scores),
    )
    return CVResult(builder, models, fold_scores, best_iterations, oof_score, oof, test_pred)


def feature_importance(models: list[lgb.Booster]) -> dict[str, float]:
    gains = np.mean([m.feature_importance(importance_type="gain") for m in models], axis=0)
    names = models[0].feature_name()
    order = np.argsort(gains)[::-1]
    return {names[i]: round(float(gains[i]), 4) for i in order}


def save_artifacts(result: CVResult, out_dir: Path, *, n_train: int, synthetic: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "competition": config.COMPETITION,
        "problem_type": config.PROBLEM_TYPE,
        "metric": config.METRIC,
        "id_col": config.ID_COL,
        "target_col": config.TARGET_COL,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": synthetic,
        "n_train_rows": n_train,
        "n_folds": len(result.models),
        "seed": config.SEED,
        "cv": {
            "oof_roc_auc": round(result.oof_score, 6),
            "fold_roc_auc": [round(s, 6) for s in result.fold_scores],
            "fold_mean": round(float(np.mean(result.fold_scores)), 6),
            "fold_std": round(float(np.std(result.fold_scores)), 6),
        },
        "best_iterations": result.best_iterations,
        "lgb_params": config.LGB_PARAMS,
        "risk_thresholds": list(config.RISK_THRESHOLDS),
        "n_features": len(result.builder.feature_names),
        "top_features": dict(list(feature_importance(result.models).items())[:15]),
        "versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    bundle = {"builder": result.builder, "models": result.models, "metadata": metadata}
    joblib.dump(bundle, out_dir / config.BUNDLE_FILENAME)
    (out_dir / config.FEATURES_FILENAME).write_text(json.dumps(result.builder.describe(), indent=2))
    (out_dir / config.METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
    logger.info("Saved model bundle, features and metadata to %s", out_dir)
    return metadata


def write_submission(test_ids: pd.Series, preds: np.ndarray, path: Path) -> pd.DataFrame:
    if len(test_ids) != len(preds):
        raise ValueError(f"{len(test_ids)} ids but {len(preds)} predictions")
    if not np.all(np.isfinite(preds)) or preds.min() < 0 or preds.max() > 1:
        raise ValueError("Predictions must be finite probabilities in [0, 1]")
    sub = pd.DataFrame({config.ID_COL: test_ids.to_numpy(), config.TARGET_COL: preds})

    # Match the official row order when sample_submission.csv is available.
    if path == config.SUBMISSION_PATH and config.SAMPLE_SUBMISSION_PATH.exists():
        sample_ids = pd.read_csv(config.SAMPLE_SUBMISSION_PATH, usecols=[0]).iloc[:, 0]
        if set(sample_ids) != set(sub[config.ID_COL]):
            raise ValueError("Test ids do not match sample_submission.csv ids")
        sub = sub.set_index(config.ID_COL).loc[sample_ids].reset_index()

    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False, header=[config.ID_COL, config.TARGET_COL])
    logger.info("Wrote %d rows to %s", len(sub), path)
    return sub


def run(
    synthetic: bool = False,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    submission_path: Path | None = None,
    n_folds: int = config.N_FOLDS,
) -> dict:
    if synthetic:
        logger.info("Using synthetic data (--synthetic)")
        train, test = validate_schema(*make_synthetic_data())
        summarize(train, "train")
        summarize(test, "test")
    else:
        train, test = load_data()

    result = train_cv(train, test, n_folds=n_folds)
    metadata = save_artifacts(result, artifacts_dir, n_train=len(train), synthetic=synthetic)
    if submission_path is None:
        submission_path = config.SYNTHETIC_SUBMISSION_PATH if synthetic else config.SUBMISSION_PATH
    write_submission(test[config.ID_COL], result.test_pred, submission_path)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="train on generated data")
    parser.add_argument("--artifacts-dir", type=Path, default=config.ARTIFACTS_DIR)
    parser.add_argument("--submission", type=Path, default=None, help="override output CSV path")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS)
    args = parser.parse_args(argv)

    config.setup_logging()
    run(args.synthetic, args.artifacts_dir, args.submission, args.folds)


if __name__ == "__main__":
    main()
