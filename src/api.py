"""FastAPI inference service.

    uvicorn src.api:app --host 0.0.0.0 --port 8000

Set ATTRITION_ARTIFACTS_DIR to serve a bundle from a non-default directory.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.data_loader import normalize_column_name
from src.predict import AttritionModel

logger = logging.getLogger(__name__)

FeatureValue = str | float | int | bool | None


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "features": {
                        "age": 29,
                        "over_time": "Yes",
                        "monthly_income": 3200,
                        "job_satisfaction": 1,
                        "marital_status": "Single",
                    }
                }
            ]
        }
    )
    features: dict[str, FeatureValue] = Field(
        ...,
        min_length=1,
        description="Raw employee record keyed by column name. Missing features are imputed.",
    )


class PredictResponse(BaseModel):
    probability: float = Field(..., ge=0.0, le=1.0)
    risk_label: Literal["low", "medium", "high"]
    missing_features: list[str] = Field(
        default_factory=list, description="Expected features absent from the request (imputed)."
    )
    ignored_features: list[str] = Field(
        default_factory=list, description="Request keys the model does not use."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    competition: str
    metric: str
    target_col: str
    n_folds: int
    synthetic: bool
    trained_at: str | None
    cv: dict[str, Any]
    risk_thresholds: list[float]
    input_features: list[str]
    model_features: list[str]
    bundle_format: str = "v1"
    models: list[str] = Field(default_factory=list)
    blend: dict[str, Any] | None = None


def create_app(model: AttritionModel | None = None, artifacts_dir: Path | None = None) -> FastAPI:
    """Build the app. Pass `model` to inject one (tests); otherwise load from disk at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model
        if app.state.model is None:
            try:
                app.state.model = AttritionModel.load(artifacts_dir or config.ARTIFACTS_DIR)
                logger.info("Model loaded")
            except FileNotFoundError as exc:
                logger.warning("Starting without a model: %s", exc)
        yield

    app = FastAPI(
        title="Employee Attrition API",
        version="1.0.0",
        description=f"Attrition probability from a blended CV ensemble ({config.COMPETITION}).",
        lifespan=lifespan,
    )

    def get_model(request: Request) -> AttritionModel:
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train`.")
        return loaded

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        loaded = getattr(request.app.state, "model", None) is not None
        return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded)

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info(m: AttritionModel = Depends(get_model)) -> ModelInfoResponse:
        meta = m.metadata
        return ModelInfoResponse(
            competition=meta.get("competition", config.COMPETITION),
            metric=meta.get("metric", config.METRIC),
            target_col=meta.get("target_col", config.TARGET_COL),
            n_folds=m.n_folds,
            synthetic=bool(meta.get("synthetic", False)),
            trained_at=meta.get("trained_at"),
            cv=meta.get("cv", {}),
            risk_thresholds=list(m.thresholds),
            input_features=m.input_columns,
            model_features=m.feature_names,
            bundle_format=meta.get("bundle_format", "v1"),
            models=list(m.blender.weights) if m.is_ensemble else ["lightgbm"],
            blend=meta.get("blend"),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, m: AttritionModel = Depends(get_model)) -> PredictResponse:
        record = {normalize_column_name(k): v for k, v in req.features.items()}
        expected = set(m.input_columns)
        result = m.predict_one(record)
        return PredictResponse(
            probability=result["probability"],
            risk_label=result["risk_label"],
            missing_features=sorted(expected - record.keys()),
            ignored_features=sorted(record.keys() - expected - {config.ID_COL}),
        )

    return app


app = create_app()
