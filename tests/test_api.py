"""API tests against a tiny model trained in-process on synthetic data (fully offline)."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.predict import AttritionModel, risk_label
from src.synthetic import make_synthetic_data
from src.train import save_artifacts, train_cv, write_submission


@pytest.fixture(scope="module")
def artifacts_dir(tmp_path_factory):
    train, test = make_synthetic_data(n_train=600, n_test=50, seed=7)
    result = train_cv(train, test, n_folds=3, num_boost_round=60, early_stopping_rounds=20)
    out = tmp_path_factory.mktemp("artifacts")
    save_artifacts(result, out, n_train=len(train), synthetic=True)
    return out


@pytest.fixture(scope="module")
def model(artifacts_dir) -> AttritionModel:
    return AttritionModel.load(artifacts_dir)


@pytest.fixture(scope="module")
def client(model):
    with TestClient(create_app(model=model)) as c:
        yield c


RECORD = {
    "Age": 26,  # non-snake_case keys are normalized
    "OverTime": "Yes",
    "marital_status": "Single",
    "monthly_income": 2500,
    "job_satisfaction": 1,
    "unknown_field": "x",
}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client, model):
    body = client.get("/model-info").json()
    assert body["n_folds"] == 3
    assert body["synthetic"] is True
    assert 0.5 <= body["cv"]["oof_roc_auc"] <= 1.0
    assert body["input_features"] == model.input_columns


def test_predict_returns_probability_and_label(client):
    r = client.post("/predict", json={"features": RECORD})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_label"] == risk_label(body["probability"])
    assert "unknown_field" in body["ignored_features"]
    assert "age" not in body["missing_features"]
    assert "distance_from_home" in body["missing_features"]


def test_predict_rejects_invalid_payloads(client):
    assert client.post("/predict", json={"features": {}}).status_code == 422
    assert client.post("/predict", json={"age": 30}).status_code == 422
    assert client.post("/predict", json={"features": {"age": [1, 2]}}).status_code == 422


def test_service_without_model_is_degraded(tmp_path):
    with TestClient(create_app(artifacts_dir=tmp_path)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json={"features": RECORD}).status_code == 503


def test_batch_predictions_match_single(model):
    _, test = make_synthetic_data(n_train=10, n_test=5, seed=3)
    batch = model.predict_proba(test)
    single = [model.predict_one(r)["probability"] for r in test.to_dict("records")]
    assert batch == pytest.approx(single)


def test_risk_label_boundaries():
    assert [risk_label(p, (0.3, 0.6)) for p in (0.0, 0.3, 0.59, 0.6, 1.0)] == [
        "low", "medium", "medium", "high", "high",
    ]


def test_submission_format(tmp_path):
    path = tmp_path / "sub.csv"
    write_submission(pd.Series([3, 1, 2]), pd.Series([0.1, 0.5, 0.9]).to_numpy(), path)
    assert path.read_text().splitlines()[0] == "id,attrition"
    with pytest.raises(ValueError):
        write_submission(pd.Series([1]), pd.Series([1.5]).to_numpy(), path)
