import numpy as np
import pandas as pd
import pytest

from src.data_loader import SchemaError, encode_target, normalize_column_name, validate_schema
from src.features import MISSING_COUNT_FEATURE, FeatureBuilder, safe_divide


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "age": [30, 40, np.nan, 50],
            "monthly_income": [3000.0, 6000.0, 9000.0, np.nan],
            "job_level": [1, 2, 0, 3],
            "total_working_years": [5, 0, 10, 20],
            "job_satisfaction": [1, 2, 3, 4],
            "environment_satisfaction": [4, 3, 2, 1],
            "over_time": ["Yes", "No", None, "Yes"],
            "attrition": [1, 0, 0, 1],
        }
    )


def test_column_name_normalization():
    assert normalize_column_name("MonthlyIncome") == "monthly_income"
    assert normalize_column_name("Monthly Income") == "monthly_income"
    assert normalize_column_name("OverTime") == "over_time"
    assert normalize_column_name("HRScore") == "hr_score"


def test_encode_target_handles_yes_no_and_rejects_garbage():
    assert encode_target(pd.Series(["Yes", "no", " YES "])).tolist() == [1, 0, 1]
    with pytest.raises(SchemaError):
        encode_target(pd.Series(["Yes", "maybe"]))


def test_validate_schema_requires_target_and_matching_test(frame):
    with pytest.raises(SchemaError):
        validate_schema(frame.drop(columns="attrition"))
    with pytest.raises(SchemaError):
        validate_schema(frame, frame.drop(columns=["attrition", "age"]))


def test_safe_divide_never_returns_inf():
    out = safe_divide(pd.Series([1.0, 2.0, 3.0]), pd.Series([0.0, 2.0, np.nan]))
    assert np.isnan(out[0]) and out[1] == 1.0 and np.isnan(out[2])
    assert safe_divide(pd.Series([4.0]), pd.Series([0.0]), plus_one=True)[0] == 4.0


def test_fit_detects_roles_and_builds_only_available_features(frame):
    fb = FeatureBuilder().fit(frame)
    assert "over_time" in fb.categorical_cols
    assert "age" in fb.numeric_cols
    assert "id" not in fb.feature_names and "attrition" not in fb.feature_names

    eng = fb.engineered_columns
    assert {"income_per_job_level", "income_per_working_year", "working_years_per_age"} <= set(eng)
    assert "satisfaction_mean" in eng  # 2 of 5 satisfaction columns present
    assert "company_years_share" not in eng  # years_at_company absent
    assert MISSING_COUNT_FEATURE in eng


def test_transform_imputes_and_sets_category_dtype(frame):
    fb = FeatureBuilder()
    X = fb.fit_transform(frame)
    numeric = fb.numeric_cols + fb.engineered_columns
    assert not X[numeric].isna().any().any()
    assert np.isfinite(X[numeric].to_numpy()).all()
    assert X.loc[2, "age"] == 40.0  # median of 30, 40, 50
    assert isinstance(X["over_time"].dtype, pd.CategoricalDtype)
    assert list(X["over_time"].cat.categories) == ["No", "Yes"]
    assert list(X.columns) == fb.feature_names


def test_transform_is_stable_for_unseen_partial_input(frame):
    fb = FeatureBuilder().fit(frame)
    X = fb.transform(pd.DataFrame({"age": ["35"], "over_time": ["Sometimes"], "extra": [1]}))
    assert list(X.columns) == fb.feature_names
    assert X.loc[0, "age"] == 35.0
    assert pd.isna(X.loc[0, "over_time"])  # unseen category -> NaN for LightGBM
    assert X.loc[0, "monthly_income"] == fb.medians["monthly_income"]


def test_transform_before_fit_raises(frame):
    with pytest.raises(RuntimeError):
        FeatureBuilder().transform(frame)
