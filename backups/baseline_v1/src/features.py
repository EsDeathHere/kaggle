"""Reusable preprocessing and feature engineering.

`FeatureBuilder` is fit on training rows only and then applied unchanged to
validation, test and API inputs, so every model sees identically shaped data:

* numeric columns are coerced with `pd.to_numeric` and median-imputed
  (medians learned at fit time, engineered features included);
* categorical columns get a fixed `category` dtype with the categories seen at
  fit time; unseen or missing values become NaN, which LightGBM handles;
* ratio and aggregate features are added only when their source columns exist.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RatioSpec:
    name: str
    numerator: str
    denominator: str
    # Add 1 to the denominator for non-negative counts that are often 0 (e.g. years).
    plus_one: bool = False


RATIO_SPECS: tuple[RatioSpec, ...] = (
    RatioSpec("income_per_job_level", "monthly_income", "job_level"),
    RatioSpec("income_per_working_year", "monthly_income", "total_working_years", plus_one=True),
    RatioSpec("working_years_per_age", "total_working_years", "age"),
    RatioSpec("company_years_share", "years_at_company", "total_working_years", plus_one=True),
    RatioSpec("role_years_share", "years_in_current_role", "years_at_company", plus_one=True),
    RatioSpec("promotion_gap_share", "years_since_last_promotion", "years_at_company", plus_one=True),
    RatioSpec("manager_years_share", "years_with_curr_manager", "years_at_company", plus_one=True),
    RatioSpec("companies_per_working_year", "num_companies_worked", "total_working_years", plus_one=True),
)

# Row-wise means over groups of related ordinal scores; built when >= 2 columns exist.
AGGREGATE_GROUPS: dict[str, tuple[str, ...]] = {
    "satisfaction_mean": (
        "environment_satisfaction",
        "job_satisfaction",
        "relationship_satisfaction",
        "work_life_balance",
        "job_involvement",
    ),
}

MISSING_COUNT_FEATURE = "n_missing"


def safe_divide(numerator: pd.Series, denominator: pd.Series, plus_one: bool = False) -> pd.Series:
    """Element-wise division that returns NaN instead of inf for zero denominators."""
    den = denominator + 1 if plus_one else denominator
    out = numerator / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _is_categorical(series: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


@dataclass
class FeatureBuilder:
    id_col: str = config.ID_COL
    target_col: str = config.TARGET_COL

    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    ratio_specs: list[RatioSpec] = field(default_factory=list)
    aggregates: dict[str, list[str]] = field(default_factory=dict)
    add_missing_count: bool = False
    medians: dict[str, float] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    fitted: bool = False

    @property
    def input_columns(self) -> list[str]:
        """Raw columns the builder expects (excluding id and target)."""
        return self.numeric_cols + self.categorical_cols

    @property
    def engineered_columns(self) -> list[str]:
        cols = [s.name for s in self.ratio_specs] + list(self.aggregates)
        return cols + ([MISSING_COUNT_FEATURE] if self.add_missing_count else [])

    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        raw = df.drop(columns=[c for c in (self.id_col, self.target_col) if c in df.columns])
        if raw.shape[1] == 0:
            raise ValueError("No feature columns to fit on")

        self.categorical_cols = [c for c in raw.columns if _is_categorical(raw[c])]
        self.numeric_cols = [c for c in raw.columns if c not in self.categorical_cols]
        self.categories = {
            c: sorted(raw[c].dropna().astype(str).unique().tolist()) for c in self.categorical_cols
        }
        numeric = set(self.numeric_cols)
        self.ratio_specs = [
            s for s in RATIO_SPECS if s.numerator in numeric and s.denominator in numeric
        ]
        self.aggregates = {}
        for name, cols in AGGREGATE_GROUPS.items():
            present = [c for c in cols if c in numeric]
            if len(present) >= 2:
                self.aggregates[name] = present
        self.add_missing_count = bool(raw.isna().any().any())

        engineered = self._engineer(self._coerce(raw))
        num_all = self.numeric_cols + self.engineered_columns
        medians = engineered[num_all].median()
        self.medians = {c: float(v) if pd.notna(v) else 0.0 for c, v in medians.items()}
        self.feature_names = num_all + self.categorical_cols
        self.fitted = True

        logger.info(
            "FeatureBuilder: %d numeric, %d categorical, %d engineered -> %d features",
            len(self.numeric_cols),
            len(self.categorical_cols),
            len(self.engineered_columns),
            len(self.feature_names),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("FeatureBuilder must be fit before transform")
        X = self._engineer(self._coerce(df))
        X = X.fillna({c: self.medians[c] for c in self.numeric_cols + self.engineered_columns})
        return X[self.feature_names]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _coerce(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select known columns with fixed dtypes; absent columns become all-NaN."""
        out: dict[str, pd.Series] = {}
        for c in self.numeric_cols:
            src = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
            out[c] = pd.to_numeric(src, errors="coerce").astype(float)
        for c in self.categorical_cols:
            src = df[c] if c in df.columns else pd.Series(pd.NA, index=df.index)
            cats = self.categories[c]
            values = src.astype("string").str.strip()
            values = values.where(values.isin(cats))  # unseen levels -> missing
            out[c] = pd.Series(pd.Categorical(values, categories=cats), index=df.index)
        return pd.DataFrame(out, index=df.index)

    def _engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        new: dict[str, pd.Series] = {}
        for s in self.ratio_specs:
            new[s.name] = safe_divide(X[s.numerator], X[s.denominator], s.plus_one)
        for name, cols in self.aggregates.items():
            new[name] = X[cols].mean(axis=1)
        if self.add_missing_count:
            new[MISSING_COUNT_FEATURE] = X[self.input_columns].isna().sum(axis=1).astype(float)
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1) if new else X

    def describe(self) -> dict:
        """JSON-serializable description of the feature contract."""
        return {
            "numeric": self.numeric_cols,
            "categorical": self.categorical_cols,
            "categories": self.categories,
            "engineered": self.engineered_columns,
            "model_features": self.feature_names,
        }
