"""Synthetic attrition-like data so the full pipeline runs before the Kaggle CSVs exist.

Columns follow the IBM HR Attrition schema (snake_case) that Playground datasets
are typically generated from; the target has a planted logistic signal so CV
AUC is meaningfully above 0.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def make_synthetic_data(
    n_train: int = 3000, n_test: int = 1000, seed: int = config.SEED, missing_rate: float = 0.02
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    age = rng.integers(18, 61, n)
    job_level = rng.integers(1, 6, n)
    total_working_years = np.clip(age - 18 - rng.integers(0, 6, n), 0, None)
    years_at_company = np.minimum(total_working_years, rng.integers(0, 25, n))
    years_in_current_role = np.minimum(years_at_company, rng.integers(0, 15, n))
    df = pd.DataFrame(
        {
            config.ID_COL: np.arange(n),
            "age": age,
            "business_travel": rng.choice(
                ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n, p=[0.1, 0.7, 0.2]
            ),
            "department": rng.choice(
                ["Research & Development", "Sales", "Human Resources"], n, p=[0.65, 0.3, 0.05]
            ),
            "distance_from_home": rng.integers(1, 30, n),
            "education": rng.integers(1, 6, n),
            "environment_satisfaction": rng.integers(1, 5, n),
            "gender": rng.choice(["Male", "Female"], n),
            "job_involvement": rng.integers(1, 5, n),
            "job_level": job_level,
            "job_role": rng.choice(
                ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager"], n
            ),
            "job_satisfaction": rng.integers(1, 5, n),
            "marital_status": rng.choice(["Single", "Married", "Divorced"], n, p=[0.3, 0.5, 0.2]),
            "monthly_income": (job_level * 3000 + rng.normal(0, 1500, n)).clip(1000).round(),
            "num_companies_worked": rng.integers(0, 10, n),
            "over_time": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
            "relationship_satisfaction": rng.integers(1, 5, n),
            "stock_option_level": rng.integers(0, 4, n),
            "total_working_years": total_working_years,
            "work_life_balance": rng.integers(1, 5, n),
            "years_at_company": years_at_company,
            "years_in_current_role": years_in_current_role,
            "years_since_last_promotion": np.minimum(years_at_company, rng.integers(0, 10, n)),
            "years_with_curr_manager": np.minimum(years_at_company, rng.integers(0, 12, n)),
        }
    )

    logit = (
        -2.0
        + 1.2 * (df["over_time"] == "Yes")
        + 0.8 * (df["marital_status"] == "Single")
        + 0.6 * (df["business_travel"] == "Travel_Frequently")
        - 0.35 * (df["job_satisfaction"] - 2.5)
        - 0.30 * (df["environment_satisfaction"] - 2.5)
        - 0.03 * (df["age"] - 36)
        - 0.00008 * (df["monthly_income"] - 9000)
        + 0.02 * (df["distance_from_home"] - 15)
        - 0.4 * (df["stock_option_level"] > 0)
    )
    df[config.TARGET_COL] = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    feature_cols = [c for c in df.columns if c not in (config.ID_COL, config.TARGET_COL)]
    for c in rng.choice(feature_cols, size=4, replace=False):
        df.loc[rng.random(n) < missing_rate, c] = np.nan

    train = df.iloc[:n_train].reset_index(drop=True)
    test = df.iloc[n_train:].drop(columns=config.TARGET_COL).reset_index(drop=True)
    return train, test
