"""Load trained artifacts and predict attrition probability.

    python -m src.predict --json '{"age": 29, "over_time": "Yes", "monthly_income": 3200}'
    python -m src.predict --input data/test.csv --output submissions/preds.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loader import normalize_column_name, normalize_columns
from src.features import FeatureBuilder


def risk_label(probability: float, thresholds: Sequence[float] = config.RISK_THRESHOLDS) -> str:
    low, high = thresholds
    if probability >= high:
        return "high"
    if probability >= low:
        return "medium"
    return "low"


class AttritionModel:
    """Fold-averaged LightGBM ensemble plus the feature pipeline it was trained with."""

    def __init__(self, builder: FeatureBuilder, models: list, metadata: dict):
        if not models:
            raise ValueError("Model bundle contains no fold models")
        self.builder = builder
        self.models = models
        self.metadata = metadata
        self.thresholds = tuple(metadata.get("risk_thresholds", config.RISK_THRESHOLDS))
        self._iterations = metadata.get("best_iterations") or [None] * len(models)

    @classmethod
    def load(cls, artifacts_dir: Path = config.ARTIFACTS_DIR) -> AttritionModel:
        path = Path(artifacts_dir) / config.BUNDLE_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"No model bundle at {path}. Run `python -m src.train` first.")
        bundle = joblib.load(path)
        return cls(bundle["builder"], bundle["models"], bundle["metadata"])

    @property
    def input_columns(self) -> list[str]:
        return self.builder.input_columns

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.builder.transform(normalize_columns(df))
        preds = [m.predict(X, num_iteration=it) for m, it in zip(self.models, self._iterations)]
        return np.clip(np.mean(preds, axis=0), 0.0, 1.0)

    def predict_records(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        df = pd.DataFrame([{normalize_column_name(k): v for k, v in r.items()} for r in records])
        probs = self.predict_proba(df)
        id_col = config.ID_COL
        return [
            {
                id_col: rec.get(id_col),
                "probability": float(p),
                "risk_label": risk_label(float(p), self.thresholds),
            }
            for rec, p in zip(df.to_dict("records"), probs)
        ]

    def predict_one(self, record: Mapping[str, Any]) -> dict[str, Any]:
        return self.predict_records([record])[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", help="single record as a JSON object")
    src.add_argument("--input", type=Path, help="CSV with one record per row")
    parser.add_argument("--output", type=Path, help="CSV output path (batch mode); default stdout")
    parser.add_argument("--artifacts-dir", type=Path, default=config.ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    model = AttritionModel.load(args.artifacts_dir)
    if args.json:
        print(json.dumps(model.predict_one(json.loads(args.json)), indent=2))
        return

    df = normalize_columns(pd.read_csv(args.input))
    probs = model.predict_proba(df)
    out = pd.DataFrame(
        {
            config.ID_COL: df[config.ID_COL] if config.ID_COL in df else np.arange(len(df)),
            config.TARGET_COL: probs,
            "risk_label": [risk_label(p, model.thresholds) for p in probs],
        }
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False)
    else:
        out.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
