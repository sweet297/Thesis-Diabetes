"""Data loading, schema validation, and canonical column mapping.

Key design choice: the Pima dataset encodes missing values as 0 for
several clinically impossible columns (you cannot have 0 BMI).
Most student papers either miss this entirely, or fix it *before*
splitting into train/test — which leaks information into the training
imputer. We preserve the zeros through loading and let the
preprocessing pipeline handle imputation fold by fold.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DATA_RAW,
    NHANES,
    NHANES_TO_SHARED,
    PIMA,
    PIMA_TO_SHARED,
    SHARED_FEATURES,
    DatasetSchema,
)

log = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when a loaded dataframe does not match its declared schema."""


# -- Schema validation ------------------------------------------------------

def _validate(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Verify the dataframe has every declared column and a binary target."""
    missing = set(schema.features) - set(df.columns)
    if missing:
        raise DataValidationError(
            f"[{schema.name}] missing required features: {sorted(missing)}"
        )
    if schema.target not in df.columns:
        raise DataValidationError(
            f"[{schema.name}] missing target column '{schema.target}'"
        )
    uniques = set(df[schema.target].dropna().unique())
    if not uniques.issubset({0, 1}):
        raise DataValidationError(
            f"[{schema.name}] target must be binary (0/1), got {uniques}"
        )


def _apply_zero_is_missing(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Replace biologically implausible zeros with NaN.

    We do this on a copy so the raw file on disk is never modified —
    a principle worth stating explicitly in the thesis: raw data is
    immutable.
    """
    if not schema.zero_is_missing:
        return df
    out = df.copy()
    for col in schema.zero_is_missing:
        n_zeros = int((out[col] == 0).sum())
        if n_zeros:
            log.info("[%s] replacing %d zeros with NaN in %s",
                     schema.name, n_zeros, col)
            out.loc[out[col] == 0, col] = np.nan
    return out


# -- Pima -------------------------------------------------------------------

def load_pima(path: Path | None = None) -> pd.DataFrame:
    """Load the Pima Indians Diabetes dataset with zeros-to-NaN applied."""
    path = path or (DATA_RAW / "diabetes_pima.csv")
    if not path.exists() and path.name == "diabetes_pima.csv":
        # Common alternate filename used in many public copies of this dataset.
        fallback = DATA_RAW / "diabetes.csv"
        if fallback.exists():
            log.info("[pima] %s not found; using %s", path.name, fallback.name)
            path = fallback

    if not path.exists():
        raise FileNotFoundError(
            f"Pima dataset not found at {path}. See docs/data_card.md "
            f"for download instructions."
        )
    df = pd.read_csv(path)
    _validate(df, PIMA)
    df = _apply_zero_is_missing(df, PIMA)
    log.info("[pima] loaded %d rows, %d positives (%.1f%%)",
             len(df), int(df[PIMA.target].sum()),
             100 * df[PIMA.target].mean())
    return df


# -- NHANES -----------------------------------------------------------------

# Raw NHANES variable codes → readable names.
_NHANES_RENAME: dict[str, str] = {
    "LBXGLU": "glucose_fasting",
    "LBXGH": "hba1c",
    "BMXBMI": "bmi",
    "RIDAGEYR": "age",
    "BPXSY1": "systolic_bp",
    "LBXTC": "total_cholesterol",
    "RIAGENDR": "sex",          # 1=male, 2=female
    "RIDRETH1": "ethnicity",    # CDC codes 1-5
    "DIQ010": "diabetes_raw",   # 1=yes, 2=no, 3=borderline, 7/9=refused/DK
}


def _derive_nhanes_target(df: pd.DataFrame) -> pd.Series:
    """Build a binary diabetes label from NHANES variables.

    We use a composite definition that follows American Diabetes
    Association criteria:
        positive if (self-reported diabetes)
                 OR (HbA1c >= 6.5%)
                 OR (fasting glucose >= 126 mg/dL)

    This is more robust than self-report alone — about 20-30% of US
    diabetes cases are undiagnosed, and the CDC uses this composite.
    """
    self_report = df.get("diabetes_raw",
                          pd.Series(index=df.index, dtype="float"))
    hba1c = df.get("hba1c", pd.Series(index=df.index, dtype="float"))
    glucose = df.get("glucose_fasting",
                      pd.Series(index=df.index, dtype="float"))

    y = ((self_report == 1) | (hba1c >= 6.5) | (glucose >= 126)).astype(int)
    # If all three are missing, the row is unlabellable
    all_missing = self_report.isna() & hba1c.isna() & glucose.isna()
    y[all_missing] = np.nan
    return y


def load_nhanes(path: Path | None = None) -> pd.DataFrame:
    """Load NHANES. Handles both raw CDC codes and pre-cleaned files."""
    path = path or (DATA_RAW / "nhanes_diabetes.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"NHANES dataset not found at {path}. See docs/data_card.md."
        )
    df = pd.read_csv(path)
    if any(col in df.columns for col in _NHANES_RENAME):
        df = df.rename(columns=_NHANES_RENAME)
        df["diabetes"] = _derive_nhanes_target(df)
        df = df.dropna(subset=["diabetes"])
        df["diabetes"] = df["diabetes"].astype(int)

    _validate(df, NHANES)
    log.info("[nhanes] loaded %d rows, %d positives (%.1f%%)",
             len(df), int(df[NHANES.target].sum()),
             100 * df[NHANES.target].mean())
    return df


# -- Cross-dataset harmonisation -------------------------------------------

def to_shared_schema(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Project a dataset onto the shared feature space (for cross-dataset)."""
    if source == "pima":
        mapping, target = PIMA_TO_SHARED, PIMA.target
    elif source == "nhanes":
        mapping, target = NHANES_TO_SHARED, NHANES.target
    else:
        raise ValueError(f"unknown source: {source}")

    out = df.rename(columns=mapping)[list(SHARED_FEATURES) + [target]].copy()
    out = out.rename(columns={target: "y"})
    return out
