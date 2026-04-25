"""Tests for preprocessing. The critical one is test_no_leakage — if
that ever fails, every downstream metric is invalid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from thesis_diabetes.config import PIMA
from thesis_diabetes.data import _apply_zero_is_missing
from thesis_diabetes.preprocess import build_preprocessor


def test_pipeline_constructs_with_defaults() -> None:
    pipe = build_preprocessor()
    names = [n for n, _ in pipe.steps]
    assert "impute" in names
    assert "scale" in names
    assert "smote" in names


def test_pipeline_can_skip_smote() -> None:
    pipe = build_preprocessor(use_smote=False)
    names = [n for n, _ in pipe.steps]
    assert "smote" not in names


def test_no_leakage_scaler_fits_on_train_only(pima_synthetic: pd.DataFrame) -> None:
    """Scaler must learn its mean from X_train, not from X_train+X_test."""
    df = _apply_zero_is_missing(pima_synthetic, PIMA)
    X = df[list(PIMA.features)]
    y = df[PIMA.target]
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0,
    )

    pipe = build_preprocessor(use_smote=False)
    pipe.fit(X_train, y_train)

    # Compare: the scaler's mean_ should align with the *imputed* training
    # set's mean, not with the full-dataset mean.
    imputer = pipe.named_steps["impute"]
    X_train_imputed = imputer.transform(X_train)
    scaler = pipe.named_steps["scale"]
    expected = X_train_imputed.mean(axis=0)
    np.testing.assert_allclose(scaler.mean_, expected, rtol=1e-6)


def test_smote_increases_minority_class(pima_synthetic: pd.DataFrame) -> None:
    """After fitting, the pipeline's estimator should see balanced classes."""
    df = _apply_zero_is_missing(pima_synthetic, PIMA)
    X = df[list(PIMA.features)]
    y = df[PIMA.target]
    pipe = build_preprocessor(use_smote=True, scale=False)
    # imblearn pipelines resample inside .fit_resample, which is applied
    # internally — we can confirm by calling the smote step directly.
    X_imp = pipe.named_steps["impute"].fit_transform(X, y)
    X_bal, y_bal = pipe.named_steps["smote"].fit_resample(X_imp, y)
    # After SMOTE the two classes should be equal in size
    counts = pd.Series(y_bal).value_counts()
    assert counts[0] == counts[1]
    # And the balanced set must not be smaller than the original
    assert len(y_bal) >= len(y)


def test_pipeline_handles_missing_values(pima_synthetic: pd.DataFrame) -> None:
    df = _apply_zero_is_missing(pima_synthetic, PIMA)
    X = df[list(PIMA.features)]
    y = df[PIMA.target]
    assert X.isna().any().any(), "fixture should contain NaNs after zero-fix"
    pipe = build_preprocessor(use_smote=False)
    pipe.fit(X, y)
    # The imputer must have learned statistics for each feature
    imputer = pipe.named_steps["impute"]
    assert imputer.n_features_in_ == X.shape[1]
