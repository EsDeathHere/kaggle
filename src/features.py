"""Reusable preprocessing and feature engineering.

`FeatureBuilder` is fit on training rows only and then applied unchanged to
validation, test and API inputs, so every model sees identically shaped data:

* numeric columns are coerced with `pd.to_numeric` and median-imputed
  (medians learned at fit time, engineered features included);
* categorical columns get a fixed `category` dtype with the categories seen at
  fit time; unseen or missing values become NaN, which LightGBM handles;
* ratio and aggregate features are added only when their source columns exist;
* frequency encoding (share of training rows with the same value) for
  categorical and high-cardinality numeric columns;
* group features: difference from, and z-score against, the group mean of key
  numeric columns grouped by the main categorical columns;
* missing-value indicators and a missing count, for columns that had missing
  values at fit time.

All of these statistics are unsupervised (no target), so fitting the builder on
the full training set does not leak the target into CV. Target encoding is
supervised and lives in `OOFTargetEncoder`, which must be fit per CV fold.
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

# Numeric columns worth comparing against their group mean, when present
# (top LightGBM gain on S6E12). Topped up with the highest-cardinality numerics.
GROUP_VALUE_PREFERRED: tuple[str, ...] = (
    "burnout_score",
    "engagement_score",
    "manager_support_score",
    "salary_hike_pct",
    "overtime_hours_per_week",
    "monthly_income",
)
MAX_GROUP_KEYS = 2
MAX_GROUP_VALUES = 6
GROUP_KEY_LEVELS = (3, 50)  # categorical columns with this many levels can be group keys
FREQ_MIN_LEVELS = 20  # numeric columns with at least this many values get frequency encoding
_NAN_KEY = "__nan__"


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

    # Switches for the extra feature families.
    freq_encode: bool = True
    group_features: bool = True
    missing_indicators: bool = True
    # Learned state for the extra feature families.
    freq_maps: dict[str, pd.Series] = field(default_factory=dict)
    group_keys: list[str] = field(default_factory=list)
    group_values: list[str] = field(default_factory=list)
    group_stats: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    indicator_cols: list[str] = field(default_factory=list)

    def __setstate__(self, state: dict) -> None:
        # Bundles pickled before the extra feature families existed lack their
        # attributes; default them to "off" so old builders behave as before.
        defaults = FeatureBuilder(freq_encode=False, group_features=False, missing_indicators=False)
        self.__dict__.update({**defaults.__dict__, **state})

    @property
    def input_columns(self) -> list[str]:
        """Raw columns the builder expects (excluding id and target)."""
        return self.numeric_cols + self.categorical_cols

    @property
    def base_feature_names(self) -> list[str]:
        """The original (v1) feature set: raw columns plus ratios and aggregates."""
        base = [s.name for s in self.ratio_specs] + list(self.aggregates)
        return self.numeric_cols + base + self.categorical_cols

    @property
    def engineered_columns(self) -> list[str]:
        cols = [s.name for s in self.ratio_specs] + list(self.aggregates)
        cols += [f"freq__{c}" for c in self.freq_maps]
        for g in self.group_keys:
            for c in self.group_values:
                cols += [f"{c}__diff_{g}", f"{c}__z_{g}"]
        cols += [f"{c}__isna" for c in self.indicator_cols]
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

        coerced = self._coerce(raw)
        self._fit_extra(coerced)
        engineered = self._engineer(coerced)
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

    def _fit_extra(self, X: pd.DataFrame) -> None:
        """Learn frequency maps, group statistics and indicator columns (no target used)."""
        self.freq_maps, self.group_keys, self.group_values, self.group_stats = {}, [], [], {}
        self.indicator_cols = []
        n = max(len(X), 1)

        if self.freq_encode:
            for c in self.input_columns:
                if c in self.categorical_cols or X[c].nunique() >= FREQ_MIN_LEVELS:
                    self.freq_maps[c] = (self._freq_key(X, c).value_counts() / n).astype(float)

        if self.group_features:
            lo, hi = GROUP_KEY_LEVELS
            keys = [c for c in self.categorical_cols if lo <= len(self.categories[c]) <= hi]
            self.group_keys = sorted(keys, key=lambda c: (-len(self.categories[c]), c))[:MAX_GROUP_KEYS]
            values = [c for c in GROUP_VALUE_PREFERRED if c in self.numeric_cols]
            extra = sorted(
                (c for c in self.numeric_cols if c not in values),
                key=lambda c: (-X[c].nunique(), c),
            )
            self.group_values = (values + extra)[:MAX_GROUP_VALUES] if self.group_keys else []
            for g in self.group_keys:
                codes = X[g].cat.codes.to_numpy()
                grouped = X[self.group_values].groupby(codes)
                means, stds = grouped.mean(), grouped.std()
                levels = np.arange(len(self.categories[g]))
                # Row -1 holds missing/unseen keys: NaN, later median-imputed.
                self.group_stats[g] = {
                    "mean": means.reindex(levels).to_numpy(dtype=float),
                    "std": stds.reindex(levels).to_numpy(dtype=float),
                }

        if self.missing_indicators:
            self.indicator_cols = [c for c in self.input_columns if X[c].isna().any()]

    def _freq_key(self, X: pd.DataFrame, c: str) -> pd.Series:
        if c in self.categorical_cols:
            return X[c].astype("string").fillna(_NAN_KEY)
        return X[c]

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
        for c, freq in self.freq_maps.items():
            # Unseen values get frequency 0; missing numerics stay NaN (median-imputed).
            mapped = self._freq_key(X, c).map(freq).astype(float)
            new[f"freq__{c}"] = mapped.where(mapped.notna() | X[c].isna(), 0.0)
        for g in self.group_keys:
            codes = X[g].cat.codes.to_numpy()
            valid = codes >= 0
            stats = self.group_stats[g]
            for j, c in enumerate(self.group_values):
                mean = np.full(len(X), np.nan)
                std = np.full(len(X), np.nan)
                mean[valid] = stats["mean"][codes[valid], j]
                std[valid] = stats["std"][codes[valid], j]
                diff = X[c].to_numpy(dtype=float) - mean
                new[f"{c}__diff_{g}"] = pd.Series(diff, index=X.index)
                z = np.divide(diff, std, out=np.full(len(X), np.nan), where=std > 0)
                new[f"{c}__z_{g}"] = pd.Series(z, index=X.index)
        for c in self.indicator_cols:
            new[f"{c}__isna"] = X[c].isna().astype(float)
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
            "frequency_encoded": list(self.freq_maps),
            "group_keys": self.group_keys,
            "group_values": self.group_values,
            "missing_indicators": self.indicator_cols,
            "model_features": self.feature_names,
        }


@dataclass
class OOFTargetEncoder:
    """Smoothed target encoding for categorical columns, safe to use inside CV.

    `fit_transform(X, y)` returns out-of-fold encodings for the rows it was fit
    on (inner K-fold, so no row sees its own target) and stores the mapping
    learned from all of them; `transform` applies that mapping to new rows
    (validation fold, test set, API). Fit it on the training part of each outer
    CV fold only. Encoding: (sum_y + alpha * prior) / (count + alpha).
    """

    cols: list[str]
    alpha: float = 20.0
    n_splits: int = 5
    seed: int = config.SEED
    prior: float = float("nan")
    maps: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        return [f"te__{c}" for c in self.cols]

    @staticmethod
    def _codes(X: pd.DataFrame, c: str) -> tuple[np.ndarray, int]:
        """Category codes with missing/unseen mapped to an extra last bucket."""
        cat = X[c].cat
        n_levels = len(cat.categories)
        codes = cat.codes.to_numpy().astype(np.int64)
        return np.where(codes < 0, n_levels, codes), n_levels + 1

    def _encode_table(self, codes: np.ndarray, y: np.ndarray, size: int) -> np.ndarray:
        sums = np.bincount(codes, weights=y, minlength=size)
        counts = np.bincount(codes, minlength=size)
        return (sums + self.alpha * self.prior) / (counts + self.alpha)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        from sklearn.model_selection import StratifiedKFold

        y = np.asarray(y, dtype=float)
        self.prior = float(y.mean())
        min_class = int(min(y.sum(), len(y) - y.sum()))
        n_splits = max(2, min(self.n_splits, min_class))
        inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        splits = list(inner.split(np.zeros(len(y)), y))

        out = {}
        for c in self.cols:
            codes, size = self._codes(X, c)
            self.maps[c] = self._encode_table(codes, y, size)
            enc = np.empty(len(y))
            for fit_idx, enc_idx in splits:
                enc[enc_idx] = self._encode_table(codes[fit_idx], y[fit_idx], size)[codes[enc_idx]]
            out[f"te__{c}"] = enc
        return pd.DataFrame(out, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.maps and self.cols:
            raise RuntimeError("OOFTargetEncoder must be fit before transform")
        out = {}
        for c in self.cols:
            codes, size = self._codes(X, c)
            table = self.maps[c]
            # Levels added after fit (should not happen with a fixed builder) -> prior.
            safe = np.where(codes < len(table), codes, len(table) - 1)
            out[f"te__{c}"] = table[safe]
        return pd.DataFrame(out, index=X.index)
