"""Load competition CSVs, normalize column names, validate schema, log a summary."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

_TARGET_MAP = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}


class SchemaError(ValueError):
    """Raised when input data does not match the expected competition schema."""


def normalize_column_name(name: object) -> str:
    """`MonthlyIncome` / `Monthly Income` / `monthly-income` -> `monthly_income`."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.strip("_").lower()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = [normalize_column_name(c) for c in df.columns]
    dupes = sorted({c for c in new_cols if new_cols.count(c) > 1})
    if dupes:
        raise SchemaError(f"Column names collide after normalization: {dupes}")
    return df.set_axis(new_cols, axis=1)


def encode_target(target: pd.Series) -> pd.Series:
    """Map a binary target (0/1, Yes/No, True/False) to int 0/1."""
    if pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target):
        encoded = target.astype(float)
    else:
        encoded = target.astype("string").str.strip().str.lower().map(_TARGET_MAP)
    bad = encoded.isna() | ~encoded.isin([0, 1])
    if bad.any():
        examples = target[bad].astype(str).unique()[:5].tolist()
        raise SchemaError(f"Target has {int(bad.sum())} non-binary values, e.g. {examples}")
    return encoded.astype(int)


def validate_schema(
    train: pd.DataFrame,
    test: pd.DataFrame | None = None,
    id_col: str = config.ID_COL,
    target_col: str = config.TARGET_COL,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Check column roles and train/test consistency. Returns (train, test) with an encoded target."""
    for name, df in (("train", train), ("test", test)):
        if df is None:
            continue
        if df.empty:
            raise SchemaError(f"{name} has no rows")
        if id_col not in df.columns:
            raise SchemaError(f"{name} is missing id column '{id_col}'")
        if df[id_col].duplicated().any():
            raise SchemaError(f"{name} has duplicated '{id_col}' values")

    if target_col not in train.columns:
        raise SchemaError(f"train is missing target column '{target_col}'")
    train = train.assign(**{target_col: encode_target(train[target_col])})
    if train[target_col].nunique() < 2:
        raise SchemaError("Target has a single class; ROC AUC is undefined")

    if test is not None:
        feature_cols = [c for c in train.columns if c not in (id_col, target_col)]
        missing = [c for c in feature_cols if c not in test.columns]
        if missing:
            raise SchemaError(f"test is missing feature columns: {missing}")
        extra = [c for c in test.columns if c not in train.columns]
        if extra:
            logger.warning("Dropping test columns not present in train: %s", extra)
            test = test.drop(columns=extra)
    return train, test


def summarize(df: pd.DataFrame, name: str, target_col: str = config.TARGET_COL) -> None:
    logger.info("%s shape: %s", name, df.shape)
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        logger.info("%s: no missing values", name)
    else:
        logger.info("%s missing values (top 10): %s", name, missing.head(10).to_dict())
    if target_col in df.columns:
        balance = df[target_col].value_counts(normalize=True).sort_index().round(4)
        logger.info("%s target balance: %s", name, balance.to_dict())


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download with: kaggle competitions download "
            f"-c {config.COMPETITION} -p {path.parent} && unzip -o {path.parent}/{config.COMPETITION}.zip "
            f"-d {path.parent}  (or run `python -m src.train --synthetic`)"
        )
    return normalize_columns(pd.read_csv(path))


def load_data(
    train_path: Path = config.TRAIN_PATH, test_path: Path = config.TEST_PATH
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = validate_schema(load_csv(train_path), load_csv(test_path))
    summarize(train, "train")
    summarize(test, "test")
    return train, test
