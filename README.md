# Employee Attrition: LightGBM CV Pipeline + FastAPI Service

Kaggle [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12): predict the probability that an employee leaves (`attrition`). Binary target, scored by ROC AUC.

The repo trains a 5-fold LightGBM ensemble, writes a Kaggle submission, and serves the same ensemble through a FastAPI app. Training and serving share one `FeatureBuilder`, so the API applies exactly the preprocessing the models were trained on.

## Pipeline

```mermaid
flowchart LR
    A["data/train.csv + test.csv"] --> B["data_loader.py: normalize names, validate schema, encode target"]
    S["--synthetic generator"] --> B
    B --> C["features.py: FeatureBuilder fit on train"]
    C --> D["train.py: 5-fold StratifiedKFold LightGBM, early stopping on AUC"]
    D --> E["OOF + per-fold ROC AUC"]
    D --> F["artifacts/: model_bundle.joblib, features.json, metadata.json"]
    D --> G["submissions/submission.csv: fold-averaged probabilities"]
    F --> H["predict.py: AttritionModel"]
    H --> I["api.py: /health, /model-info, /predict"]
```

## Layout

```
data/            train.csv, test.csv, sample_submission.csv   (gitignored)
artifacts/       model bundle, feature contract, metadata      (gitignored)
submissions/     generated CSVs                                (gitignored)
src/
  config.py        paths, column roles, CV folds=5, seed=42, LightGBM params, risk thresholds
  data_loader.py   load CSVs, snake_case column names, schema checks, shape/missing/balance logs
  features.py      FeatureBuilder: median imputation, category dtypes, ratios/aggregates if columns exist
  synthetic.py     IBM-HR-style generated data for the --synthetic dry run
  train.py         CV training, artifact export, submission writer
  models.py        LightGBM / HistGradientBoosting / optional XGBoost, CatBoost wrappers
  blend.py         probability, logit and rank blending with OOF-optimized weights
  train_ensemble.py  multi-model CV, per-model preds, blend, baseline gate
  predict.py       AttritionModel: load bundle, predict one record or a batch (CLI too)
  api.py           FastAPI app
tests/
  test_features.py
  test_api.py      trains a tiny model on synthetic data in a temp dir, so pytest runs offline
```

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12
pip install -r requirements.txt

pytest                                   # offline, ~10 s

python -m src.train --synthetic          # full dry run without Kaggle data
                                         # -> submissions/submission_synthetic.csv
```

With the real data (needs `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`, and the competition rules accepted on the website):

```bash
kaggle competitions download -c playground-series-s6e12 -p data
unzip -o data/playground-series-s6e12.zip -d data

python -m src.train                      # -> artifacts/ + submissions/submission.csv
```

### Ensemble (v2)

```bash
python -m src.train_ensemble                              # lgb_d2,lgb_nl7,lgb_base,hgb,xgb,cat
python -m src.train_ensemble --models lgb_d2,hgb          # any subset
python -m src.train_ensemble --synthetic --folds 3        # offline dry run
```

All models use the same `StratifiedKFold(5, shuffle=True, random_state=42)` split as `src.train`. XGBoost and CatBoost are used only when installed (`pip install xgboost catboost`); otherwise they are skipped with a warning. Per-model OOF and test arrays go to `artifacts/preds/`. Blend weights are optimized on OOF ROC AUC for probability, logit and rank averaging, and the best method is kept. The run replaces `artifacts/model_bundle.joblib` and `submissions/submission.csv` only when the blended OOF AUC beats `config.BASELINE_OOF_AUC` (0.835534). Otherwise it writes `artifacts/candidate/` and `submissions/submission_candidate.csv`. `predict.py` and the API load both bundle formats.

Features added in v2 (`src/features.py`): frequency encoding of categorical and high-cardinality numeric columns, difference and z-score from the group mean for key numeric columns grouped by `job_role` and `department`, missing indicators, and smoothed target encoding (`OOFTargetEncoder`, fit inside each CV fold with an inner 5-fold for the training rows). On this dataset they move AUC by about +0.0001. Most of the v2 gain comes from shallow trees (depth 2).

Column names are normalized to snake_case on load (`MonthlyIncome` becomes `monthly_income`), and a `Yes`/`No` target is mapped to 1/0. Feature roles are inferred from dtypes: non-numeric columns become LightGBM categoricals, the rest are numeric. Ratio and aggregate features are added only when their source columns exist, so the pipeline runs on whatever columns the competition ships.

### Predict from the command line

```bash
python -m src.predict --json '{"age": 29, "over_time": "Yes", "monthly_income": 3200}'
python -m src.predict --input data/test.csv --output submissions/preds_with_labels.csv
```

### Serve the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
# docs at http://localhost:8000/docs
```

| Endpoint | Returns |
| --- | --- |
| `GET /health` | `{"status": "ok", "model_loaded": true}`; `degraded` when no bundle is found |
| `GET /model-info` | CV scores, fold count, thresholds, expected input features |
| `POST /predict` | `probability`, `risk_label` (`low` < 0.3 ≤ `medium` < 0.6 ≤ `high`), plus which features were imputed or ignored |

```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"features": {"age": 29, "over_time": "Yes", "monthly_income": 3200, "job_satisfaction": 1}}'
```

Missing features are median-imputed (numeric) or left as NaN (categorical), and the response lists them in `missing_features`, so callers can see when a prediction rests on partial input. Unseen category values also map to NaN. Set `ATTRITION_ARTIFACTS_DIR` to serve a bundle from another directory.

## Submit

```bash
head -3 submissions/submission.csv       # header must be: id,attrition
kaggle competitions submit -c playground-series-s6e12 \
  -f submissions/submission.csv -m "lgbm 5fold cv=<OOF_AUC>"
kaggle competitions submissions -c playground-series-s6e12
```

When `data/sample_submission.csv` exists, the writer checks that the ids match it and uses its row order.

## CV vs Public LB

The OOF AUC comes from `artifacts/metadata.json` (`cv.oof_roc_auc`). Log every submission here so you can see whether CV gains carry over to the leaderboard.

| Date | Change | OOF ROC AUC | Fold std | Public LB | Notes |
| --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | Baseline LightGBM, 5-fold, default features | 0.835534 | 0.000547 | 0.83690 | 31 features, num_leaves=31 |
| 2026-12-30 | Ensemble v2: freq/group/missing features + OOF target encoding; blend of lgb_d2, lgb_nl7, lgb_base (hgb trained, weight 0) | 0.836115 | 0.000590 | | 85 features; prob blend 0.528/0.220/0.252; per-model OOF: lgb_d2 0.835971, lgb_nl7 0.835843, lgb_base 0.835534, hgb 0.835503; xgb/cat not installed |

## Reproducibility

`config.SEED = 42` fixes the fold split and LightGBM seeds. `metadata.json` records the parameters, best iteration per fold, top features by gain, and library versions.

## Results (ROC AUC)

| Experiment | Features / Model | CV (OOF ROC AUC) | Public LB | Notes |
| --- | --- | --- | --- | --- |
| Synthetic smoke run | 33 (LightGBM 5-fold) | 0.72816 | - | Pipeline validation only |
| Baseline v1 | LightGBM 5-fold (699,689 rows) | 0.835534 | 0.83690 | `lr=0.03`, `num_leaves=31`, `std=0.000547` |
| Experiment v2 | *(isi nama model / blend)* | *(isi OOF baru)* | 0.83735 | `+0.00045` vs baseline |
