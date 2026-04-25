"""Pytest fixtures shared across test modules.

We generate synthetic datasets rather than depending on the real Pima
and NHANES files. This keeps the test suite fast, deterministic, and
runnable in CI without any data downloads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

RNG = np.random.default_rng(42)


@pytest.fixture
def pima_synthetic() -> pd.DataFrame:
    """Pima-shaped synthetic data, including the zeros-as-missing quirk."""
    n = 500
    df = pd.DataFrame({
        "Pregnancies": RNG.integers(0, 15, n),
        "Glucose": RNG.normal(120, 30, n).clip(40, 250),
        "BloodPressure": RNG.normal(70, 12, n).clip(30, 120),
        "SkinThickness": RNG.normal(25, 10, n).clip(5, 60),
        "Insulin": RNG.normal(80, 50, n).clip(10, 600),
        "BMI": RNG.normal(32, 7, n).clip(15, 60),
        "DiabetesPedigreeFunction": RNG.gamma(2, 0.3, n),
        "Age": RNG.integers(21, 80, n),
    })
    # Inject some implausible zeros like the real Pima dataset
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        zero_idx = RNG.choice(n, size=int(0.05 * n), replace=False)
        df.loc[zero_idx, col] = 0

    logits = (
        -6 + 0.03 * df["Glucose"] + 0.05 * df["BMI"]
        + 0.02 * df["Age"] + 0.5 * df["DiabetesPedigreeFunction"]
    )
    probs = 1 / (1 + np.exp(-logits))
    df["Outcome"] = (RNG.uniform(0, 1, n) < probs).astype(int)
    return df


@pytest.fixture
def nhanes_synthetic() -> pd.DataFrame:
    """NHANES-shaped synthetic data (already in readable column names)."""
    n = 1200
    df = pd.DataFrame({
        "glucose_fasting": RNG.normal(105, 25, n).clip(60, 300),
        "hba1c": RNG.normal(5.7, 1.0, n).clip(4.0, 12.0),
        "bmi": RNG.normal(29, 6, n).clip(15, 55),
        "age": RNG.integers(18, 80, n),
        "systolic_bp": RNG.normal(125, 15, n).clip(80, 200),
        "total_cholesterol": RNG.normal(190, 35, n).clip(100, 350),
        "sex": RNG.choice([1, 2], n),
        "ethnicity": RNG.choice([1, 2, 3, 4, 5], n, p=[0.15, 0.1, 0.45, 0.2, 0.1]),
    })
    # Composite label: diabetic if HbA1c >= 6.5 or glucose >= 126
    df["diabetes"] = ((df["hba1c"] >= 6.5) | (df["glucose_fasting"] >= 126)).astype(int)
    # Inject a little noise so the label isn't perfectly separable
    flip = RNG.uniform(0, 1, n) < 0.03
    df.loc[flip, "diabetes"] = 1 - df.loc[flip, "diabetes"]
    return df
