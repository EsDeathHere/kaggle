"""Multi-model CV training on one shared 5-fold split, then OOF-optimized blending.

    python -m src.train_ensemble                          # real data, default model set
    python -m src.train_ensemble --models lgb_d2,hgb      # subset
    python -m src.train_ensemble --synthetic --folds 3    # offline dry run

Every model sees the same StratifiedKFold(n_folds, shuffle=True, seed) split as
src.train, so OOF scores are directly comparable with the v1 baseline.
Per fold: the target encoder is fit on the training part only (inner K-fold
for the training rows), then each model is trained with early stopping on the
validation part. Per-model OOF and fold-averaged test predictions go to
artifacts/preds/, blend weights are optimized on OOF ROC AUC, and the result
only replaces submissions/submission.csv and the served bundle when it beats
config.BASELINE_OOF_AUC.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import dataclass, field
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
from src.blend import Blender, compare_blends
from src.data_loader import load_data, summarize, validate_schema
from src.features import FeatureBuilder, OOFTargetEncoder
from src.models import (
    DEFAULT_MODELS,
    OPTIONAL_DEPS,
    FoldArtifacts,
    LGBModel,
    is_available,
    make_model,
    resolve_models,
)
from src.synthetic import make_synthetic_data
from src.train import write_submission

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "ensemble-v2"
# Models trained on the original v1 feature set (raw + ratios), as an ablation
# and a reproduction of the baseline. Everything else gets the full set.
BASE_FEATURE_MODELS = {"lgb_base"}


@dataclass
class EnsembleResult:
    builder: FeatureBuilder
    folds: list[FoldArtifacts]
    model_features: dict[str, list[str]]
    blender: Blender
    oof: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    cv_table: list[dict]
    blend_table: list[dict]
    oof_score: float
    fold_scores: list[float]
    blend_oof: np.ndarray
    blend_test: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)


def _with_te(X: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([X, te], axis=1)


def train_ensemble(
    train: pd.DataFrame,
    test: pd.DataFrame,
    models: list[str] | tuple[str, ...] = DEFAULT_MODELS,
    n_folds: int = config.N_FOLDS,
    seed: int = config.SEED,
    num_rounds: int | None = None,
    early_stopping: int | None = None,
    te_alpha: float = 20.0,
) -> EnsembleResult:
    names = resolve_models(list(models))
    logger.info("Models: %s", names)
    y = train[config.TARGET_COL].to_numpy()

    # Unsupervised statistics only (frequencies, group means, medians): no target leak.
    builder = FeatureBuilder().fit(train)
    X = builder.transform(train)
    X_test = builder.transform(test)
    te_cols = list(builder.categorical_cols)
    te_names = [f"te__{c}" for c in te_cols]
    full = builder.feature_names + te_names
    model_features = {n: (builder.base_feature_names if n in BASE_FEATURE_MODELS else full) for n in names}

    oof = {n: np.zeros(len(train)) for n in names}
    test_pred = {n: np.zeros(len(test)) for n in names}
    fold_auc = {n: [] for n in names}
    best_its = {n: [] for n in names}
    timings = {n: 0.0 for n in names}
    folds: list[FoldArtifacts] = []

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        te = OOFTargetEncoder(te_cols, alpha=te_alpha, seed=seed)
        X_tr = _with_te(X.iloc[tr_idx], te.fit_transform(X.iloc[tr_idx], y[tr_idx]))
        X_va = _with_te(X.iloc[va_idx], te.transform(X.iloc[va_idx]))
        X_te = _with_te(X_test, te.transform(X_test))

        fold_models = {}
        for n in names:
            t0 = time.time()
            cols = model_features[n]
            m = make_model(n, seed, num_rounds=num_rounds, early_stopping=early_stopping)
            m.fit(X_tr[cols], y[tr_idx], X_va[cols], y[va_idx])
            oof[n][va_idx] = m.predict(X_va[cols])
            test_pred[n] += m.predict(X_te[cols]) / n_folds
            score = roc_auc_score(y[va_idx], oof[n][va_idx])
            fold_auc[n].append(float(score))
            best_its[n].append(int(m.best_iteration or 0))
            timings[n] += time.time() - t0
            logger.info("Fold %d/%d  %-9s AUC = %.5f  (iters=%s, %.0fs)",
                        fold, n_folds, n, score, m.best_iteration, time.time() - t0)
            fold_models[n] = m
        folds.append(FoldArtifacts(te, fold_models))

    cv_table = [
        {
            "model": n,
            "features": len(model_features[n]),
            "oof_roc_auc": round(float(roc_auc_score(y, oof[n])), 6),
            "fold_mean": round(float(np.mean(fold_auc[n])), 6),
            "fold_std": round(float(np.std(fold_auc[n])), 6),
            "fold_roc_auc": [round(s, 6) for s in fold_auc[n]],
            "best_iterations": best_its[n],
            "train_seconds": round(timings[n], 1),
        }
        for n in names
    ]
    for row in cv_table:
        logger.info("%-9s OOF AUC = %.6f  fold std = %.6f", row["model"], row["oof_roc_auc"], row["fold_std"])

    blender, blend_table = compare_blends(y, oof)
    blend_oof = blender.blend(oof)
    blend_test = blender.blend(test_pred)
    oof_score = float(roc_auc_score(y, blend_oof))
    fold_scores = [float(roc_auc_score(y[va], blend_oof[va])) for _, va in skf.split(X, y)]
    for row in blend_table:
        logger.info("blend %-5s %-9s OOF AUC = %.6f", row["method"], row["weights"], row["oof_roc_auc"])
    logger.info("Chosen blend: %s %s -> OOF AUC = %.6f", blender.method, blender.weights, oof_score)

    return EnsembleResult(builder, folds, model_features, blender, oof, test_pred, cv_table, blend_table,
                          oof_score, fold_scores, blend_oof, blend_test, timings)


def save_predictions(result: EnsembleResult, preds_dir: Path, train_ids, test_ids) -> None:
    preds_dir.mkdir(parents=True, exist_ok=True)
    for n in result.oof:
        np.save(preds_dir / f"oof_{n}.npy", result.oof[n])
        np.save(preds_dir / f"test_{n}.npy", result.test[n])
    np.save(preds_dir / "oof_blend.npy", result.blend_oof)
    np.save(preds_dir / "test_blend.npy", result.blend_test)
    np.save(preds_dir / "train_ids.npy", np.asarray(train_ids))
    np.save(preds_dir / "test_ids.npy", np.asarray(test_ids))
    logger.info("Saved per-model OOF/test predictions to %s", preds_dir)


def _top_features(result: EnsembleResult, k: int = 15) -> dict[str, float]:
    """Mean fold gain of the best LightGBM member (the only family with native gain)."""
    scores = {r["model"]: r["oof_roc_auc"] for r in result.cv_table}
    lgb_names = [n for n in result.oof if isinstance(result.folds[0].models[n], LGBModel)]
    if not lgb_names:
        return {}
    best = max(lgb_names, key=scores.__getitem__)
    imps = [f.models[best].importance() for f in result.folds]
    mean = {c: float(np.mean([i[c] for i in imps])) for c in imps[0]}
    return {c: round(v, 4) for c, v in sorted(mean.items(), key=lambda kv: -kv[1])[:k]}


def build_metadata(result: EnsembleResult, *, n_train: int, synthetic: bool, beats_baseline: bool | None) -> dict:
    n_features = len(set().union(*result.model_features.values()))
    return {
        "competition": config.COMPETITION,
        "problem_type": config.PROBLEM_TYPE,
        "metric": config.METRIC,
        "id_col": config.ID_COL,
        "target_col": config.TARGET_COL,
        "bundle_format": BUNDLE_FORMAT,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": synthetic,
        "n_train_rows": n_train,
        "n_folds": len(result.folds),
        "seed": config.SEED,
        "cv": {
            "oof_roc_auc": round(result.oof_score, 6),
            "fold_roc_auc": [round(s, 6) for s in result.fold_scores],
            "fold_mean": round(float(np.mean(result.fold_scores)), 6),
            "fold_std": round(float(np.std(result.fold_scores)), 6),
        },
        "baseline_oof_roc_auc": config.BASELINE_OOF_AUC,
        "beats_baseline": beats_baseline,
        "blend": {"method": result.blender.method, "weights": result.blender.weights},
        "blend_comparison": result.blend_table,
        "cv_table": result.cv_table,
        "models": list(result.oof),
        "model_params": {n: _params_of(result.folds[0].models[n]) for n in result.oof},
        "optional_models": {k: is_available(v) for k, v in OPTIONAL_DEPS.items()},
        "n_features": n_features,
        "n_features_per_model": {n: len(c) for n, c in result.model_features.items()},
        "target_encoding": {"columns": result.folds[0].target_encoder.cols,
                            "alpha": result.folds[0].target_encoder.alpha},
        "risk_thresholds": list(config.RISK_THRESHOLDS),
        "top_features": _top_features(result),
        "versions": _versions(),
    }


def _params_of(model) -> dict:
    return {k: v for k, v in model.params.items()}


def _versions() -> dict:
    out = {"python": platform.python_version(), "lightgbm": lgb.__version__,
           "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    for dep in OPTIONAL_DEPS.values():
        if is_available(dep):
            out[dep] = __import__(dep).__version__
    return out


def save_bundle(result: EnsembleResult, out_dir: Path, metadata: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format": BUNDLE_FORMAT,
        "builder": result.builder,
        "folds": result.folds,
        "model_features": result.model_features,
        "blender": result.blender,
        "metadata": metadata,
    }
    joblib.dump(bundle, out_dir / config.BUNDLE_FILENAME, compress=3)
    features = {**result.builder.describe(),
                "target_encoded": result.folds[0].target_encoder.feature_names,
                "model_features_by_model": result.model_features}
    (out_dir / config.FEATURES_FILENAME).write_text(json.dumps(features, indent=2))
    (out_dir / config.METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
    logger.info("Saved ensemble bundle, features and metadata to %s", out_dir)


def run(
    models: list[str] | tuple[str, ...] = DEFAULT_MODELS,
    synthetic: bool = False,
    artifacts_dir: Path = config.ARTIFACTS_DIR,
    n_folds: int = config.N_FOLDS,
    baseline: float = config.BASELINE_OOF_AUC,
    num_rounds: int | None = None,
) -> dict:
    if synthetic:
        train, test = validate_schema(*make_synthetic_data())
        summarize(train, "train")
    else:
        train, test = load_data()

    result = train_ensemble(train, test, models=models, n_folds=n_folds, num_rounds=num_rounds)
    save_predictions(result, artifacts_dir / config.PREDS_DIRNAME, train[config.ID_COL], test[config.ID_COL])

    if synthetic:
        metadata = build_metadata(result, n_train=len(train), synthetic=True, beats_baseline=None)
        save_bundle(result, artifacts_dir, metadata)
        write_submission(test[config.ID_COL], result.blend_test, config.SYNTHETIC_SUBMISSION_PATH)
        return metadata

    beats = result.oof_score > baseline
    metadata = build_metadata(result, n_train=len(train), synthetic=False, beats_baseline=beats)
    if beats:
        logger.info("OOF AUC %.6f beats baseline %.6f: replacing bundle and submission.csv",
                    result.oof_score, baseline)
        save_bundle(result, artifacts_dir, metadata)
        write_submission(test[config.ID_COL], result.blend_test, config.SUBMISSION_PATH)
    else:
        logger.warning("OOF AUC %.6f does not beat baseline %.6f: keeping submission.csv and the "
                       "served bundle; writing candidates instead", result.oof_score, baseline)
        save_bundle(result, artifacts_dir / config.CANDIDATE_DIRNAME, metadata)
        write_submission(test[config.ID_COL], result.blend_test, config.CANDIDATE_SUBMISSION_PATH)
        served = artifacts_dir / config.METADATA_FILENAME
        if served.exists():
            current = json.loads(served.read_text())
            current["last_ensemble_candidate"] = {k: metadata[k] for k in
                                                  ("trained_at", "cv", "blend", "cv_table", "n_features")}
            served.write_text(json.dumps(current, indent=2))
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="comma-separated: lgb_d2,lgb_nl7,lgb_base,hgb,xgb,cat (missing libs are skipped)")
    parser.add_argument("--synthetic", action="store_true", help="train on generated data")
    parser.add_argument("--artifacts-dir", type=Path, default=config.ARTIFACTS_DIR)
    parser.add_argument("--folds", type=int, default=config.N_FOLDS)
    parser.add_argument("--baseline", type=float, default=config.BASELINE_OOF_AUC)
    parser.add_argument("--num-rounds", type=int, default=None, help="cap boosting rounds (smoke runs)")
    args = parser.parse_args(argv)

    config.setup_logging()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run(models, args.synthetic, args.artifacts_dir, args.folds, args.baseline, args.num_rounds)


if __name__ == "__main__":
    main()
