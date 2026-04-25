"""Tests for the data loading layer."""
from __future__ import annotations

import pandas as pd
import pytest

from thesis_diabetes.config import PIMA
from thesis_diabetes.data import (
    DataValidationError,
    _apply_zero_is_missing,
    _validate,
    to_shared_schema,
)


def test_schema_rejects_missing_features(pima_synthetic: pd.DataFrame) -> None:
    broken = pima_synthetic.drop(columns=["BMI"])
    with pytest.raises(DataValidationError, match="missing required features"):
        _validate(broken, PIMA)


def test_schema_rejects_non_binary_target(pima_synthetic: pd.DataFrame) -> None:
    broken = pima_synthetic.copy()
    broken.loc[0, "Outcome"] = 2
    with pytest.raises(DataValidationError, match="must be binary"):
        _validate(broken, PIMA)


def test_zeros_become_nan_for_implausible_columns(pima_synthetic: pd.DataFrame) -> None:
    n_before = (pima_synthetic["BMI"] == 0).sum()
    assert n_before > 0, "fixture should have injected some zeros"
    cleaned = _apply_zero_is_missing(pima_synthetic, PIMA)
    assert cleaned["BMI"].isna().sum() == n_before
    assert (cleaned["BMI"] == 0).sum() == 0


def test_pregnancies_zeros_preserved(pima_synthetic: pd.DataFrame) -> None:
    """Zero pregnancies is biologically valid — must NOT be set to NaN."""
    cleaned = _apply_zero_is_missing(pima_synthetic, PIMA)
    # Any zeros in Pregnancies should still be zeros, not NaNs
    assert (cleaned["Pregnancies"] == 0).sum() == (pima_synthetic["Pregnancies"] == 0).sum()


def test_cross_dataset_projection_aligns_columns(pima_synthetic: pd.DataFrame,
                                                 nhanes_synthetic: pd.DataFrame) -> None:
    pima_shared = to_shared_schema(pima_synthetic, "pima")
    nhanes_shared = to_shared_schema(nhanes_synthetic, "nhanes")
    # Both projections must have identical columns in the same order
    assert list(pima_shared.columns) == list(nhanes_shared.columns)
    assert "y" in pima_shared.columns
    assert "y" in nhanes_shared.columns


def test_cross_dataset_rejects_unknown_source(pima_synthetic: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="unknown source"):
        to_shared_schema(pima_synthetic, "made_up")
