"""Tests for the v2 feature families, target encoding, blending and the ensemble bundle."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from src import config
from src.api import create_app
from src.blend import Blender, compare_blends
from src.features import FeatureBuilder, OOFTargetEncoder
from src.models import resolve_models
from src.predict import AttritionModel
from src.synthetic import make_synthetic_data
from src.train_ensemble import build_metadata, save_bundle, save_predictions, train_ensemble


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    role = rng.choice(["a", "b", "c", "d"], n)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "burnout_score": rng.normal(5, 2, n) + (role == "a") * 3,
            "engagement_score": rng.normal(5, 2, n),
            "monthly_income": rng.integers(1000, 9000, n).astype(float),
            "job_role": role,
            "work_mode": rng.choice(["Onsite", "Remote", "Hybrid"], n),
            "flag": rng.choice([True, False], n),
            "attrition": rng.integers(0, 2, n),
        }
    ).assign(engagement_score=lambda d: d.engagement_score.mask(d.index % 10 == 0))


def test_frequency_encoding_uses_fit_shares_and_zero_for_unseen(frame):
    fb = FeatureBuilder().fit(frame)
    assert {"freq__job_role", "freq__work_mode", "freq__monthly_income"} <= set(fb.feature_names)
    X = fb.transform(frame)
    share_a = (frame.job_role == "a").mean()
    assert X.loc[frame.job_role == "a", "freq__job_role"].iloc[0] == pytest.approx(share_a)
    new = fb.transform(pd.DataFrame({"monthly_income": [123456.0]}))
    assert new.loc[0, "freq__monthly_income"] == 0.0


def test_group_features_are_diff_and_z_from_group_mean(frame):
    fb = FeatureBuilder().fit(frame)
    assert fb.group_keys == ["job_role", "work_mode"]  # 4 and 3 levels; bool `flag` has 2
    X = fb.transform(frame)
    mask = frame.job_role == "a"
    expected = frame.burnout_score[mask] - frame.burnout_score[mask].mean()
    np.testing.assert_allclose(X.loc[mask, "burnout_score__diff_job_role"], expected)
    np.testing.assert_allclose(
        X.loc[mask, "burnout_score__z_job_role"], expected / frame.burnout_score[mask].std()
    )


def test_missing_indicators_and_count(frame):
    fb = FeatureBuilder().fit(frame)
    assert fb.indicator_cols == ["engagement_score"]
    X = fb.transform(frame)
    assert X["engagement_score__isna"].sum() == frame.engagement_score.isna().sum()
    assert np.isfinite(X[fb.numeric_cols + fb.engineered_columns].to_numpy()).all()


def test_feature_families_can_be_disabled(frame):
    fb = FeatureBuilder(freq_encode=False, group_features=False, missing_indicators=False).fit(frame)
    assert not any(n.startswith("freq__") or "__diff_" in n or n.endswith("__isna") for n in fb.feature_names)
    assert fb.feature_names == fb.base_feature_names[: len(fb.numeric_cols)] + [
        c for c in fb.engineered_columns] + fb.categorical_cols


def test_old_pickled_builder_without_new_fields_still_transforms(frame):
    fb = FeatureBuilder(freq_encode=False, group_features=False, missing_indicators=False).fit(frame)
    state = {k: v for k, v in fb.__dict__.items()
             if k not in {"freq_encode", "group_features", "missing_indicators", "freq_maps",
                          "group_keys", "group_values", "group_stats", "indicator_cols"}}
    old = FeatureBuilder.__new__(FeatureBuilder)
    old.__setstate__(state)
    assert list(old.transform(frame).columns) == fb.feature_names


def test_target_encoder_is_out_of_fold_and_smoothed():
    # One level per row: an in-sample encoding would equal the row's own target.
    n = 200
    X = pd.DataFrame({"k": pd.Categorical(np.arange(n).astype(str))})
    y = np.random.default_rng(1).integers(0, 2, n)
    te = OOFTargetEncoder(["k"], alpha=10.0)
    enc = te.fit_transform(X, y)["te__k"].to_numpy()
    # Every level is unseen in its inner fit split, so each row gets its inner-fold prior.
    assert len(np.unique(enc.round(12))) <= te.n_splits
    assert np.all(np.abs(enc - y.mean()) < 0.1)

    full = te.transform(X)["te__k"].to_numpy()
    expected = (y + 10 * y.mean()) / (1 + 10)
    np.testing.assert_allclose(full, expected)
    unseen = te.transform(pd.DataFrame({"k": pd.Categorical([np.nan], categories=X.k.cat.categories)}))
    assert unseen.iloc[0, 0] == pytest.approx(y.mean())


def test_blender_methods_preserve_ordering_and_probability_range():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    a = np.clip(0.3 * y + rng.uniform(0, 0.7, 2000), 0.001, 0.999)
    b = np.clip(0.2 * y + rng.uniform(0, 0.8, 2000), 0.001, 0.999)
    oof = {"a": a, "b": b}
    best, table = compare_blends(y, oof)
    assert {(r["method"], r["weights"]) for r in table} == {
        (m, w) for m in ("prob", "logit", "rank") for w in ("equal", "optimized")
    }
    assert roc_auc_score(y, best.blend(oof)) >= max(r["oof_roc_auc"] for r in table) - 1e-6
    rank = Blender.fit_rank({"a": 1, "b": 1}, oof)
    out = rank.blend(oof)
    assert out.min() >= 0 and out.max() <= 1
    ref = np.mean([np.argsort(np.argsort(a)), np.argsort(np.argsort(b))], axis=0)
    assert roc_auc_score(y, out) == pytest.approx(roc_auc_score(y, ref), abs=2e-3)


def test_resolve_models_skips_missing_optional_and_keeps_lightgbm(monkeypatch):
    monkeypatch.setattr("src.models.is_available", lambda m: False)
    assert resolve_models(["hgb", "xgb", "cat"]) == ["lgb_d2", "hgb"]
    with pytest.raises(ValueError):
        resolve_models(["nope"])


@pytest.fixture(scope="module")
def ensemble_dir(tmp_path_factory):
    train, test = make_synthetic_data(n_train=800, n_test=60, seed=11)
    result = train_ensemble(train, test, models=["lgb_d2", "lgb_base", "hgb"], n_folds=3,
                            num_rounds=80, early_stopping=20)
    out = tmp_path_factory.mktemp("ensemble")
    save_predictions(result, out / config.PREDS_DIRNAME, train["id"], test["id"])
    meta = build_metadata(result, n_train=len(train), synthetic=True, beats_baseline=None)
    save_bundle(result, out, meta)
    return out, result, test


def test_ensemble_artifacts_and_metadata(ensemble_dir):
    out, result, test = ensemble_dir
    for name in ("lgb_d2", "lgb_base", "hgb", "blend"):
        assert (out / "preds" / f"oof_{name}.npy").exists()
        assert np.load(out / "preds" / f"test_{name}.npy").shape == (len(test),)
    meta = json.loads((out / config.METADATA_FILENAME).read_text())
    assert meta["bundle_format"] == "ensemble-v2"
    assert {r["model"] for r in meta["cv_table"]} == {"lgb_d2", "lgb_base", "hgb"}
    assert sum(meta["blend"]["weights"].values()) == pytest.approx(1.0)
    assert meta["n_features"] > meta["n_features_per_model"]["lgb_base"]


def test_ensemble_bundle_reproduces_test_predictions_and_serves(ensemble_dir):
    out, result, test = ensemble_dir
    model = AttritionModel.load(out)
    assert model.is_ensemble and model.n_folds == 3
    np.testing.assert_allclose(model.predict_proba(test), result.blend_test, atol=1e-9)
    single = [model.predict_one(r)["probability"] for r in test.head(5).to_dict("records")]
    np.testing.assert_allclose(single, result.blend_test[:5], atol=1e-9)

    with TestClient(create_app(model=model)) as c:
        info = c.get("/model-info").json()
        assert info["bundle_format"] == "ensemble-v2" and info["n_folds"] == 3
        assert any(f.startswith("te__") for f in info["model_features"])
        r = c.post("/predict", json={"features": {"age": 30, "over_time": "Yes"}})
        assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
