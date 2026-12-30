"""Centralized configuration: paths, column roles, CV and model settings."""

from __future__ import annotations

import logging
import os
from pathlib import Path

# --- Competition -----------------------------------------------------------
COMPETITION = "playground-series-s6e12"
PROBLEM_TYPE = "binary"
METRIC = "roc_auc"
ID_COL = "id"
TARGET_COL = "attrition"

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = Path(os.environ.get("ATTRITION_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submission.csv"
SYNTHETIC_SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_synthetic.csv"
CANDIDATE_SUBMISSION_PATH = SUBMISSIONS_DIR / "submission_candidate.csv"
PREDS_DIRNAME = "preds"  # per-model OOF/test arrays, under the artifacts dir
CANDIDATE_DIRNAME = "candidate"  # bundle that did not beat the baseline

# OOF ROC AUC of the v1 LightGBM baseline on the same split; the ensemble only
# replaces submission.csv and the served bundle when it beats this.
BASELINE_OOF_AUC = 0.835534

BUNDLE_FILENAME = "model_bundle.joblib"
FEATURES_FILENAME = "features.json"
METADATA_FILENAME = "metadata.json"

# --- Cross-validation ------------------------------------------------------
N_FOLDS = 5
SEED = 42

# --- LightGBM --------------------------------------------------------------
LGB_PARAMS: dict = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}
NUM_BOOST_ROUND = 5000
EARLY_STOPPING_ROUNDS = 200

# --- Inference -------------------------------------------------------------
# probability < LOW -> "low"; LOW <= p < HIGH -> "medium"; p >= HIGH -> "high"
RISK_THRESHOLDS: tuple[float, float] = (0.3, 0.6)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
