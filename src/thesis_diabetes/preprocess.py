"""Preprocessing as a single sklearn Pipeline.

Design principle — *no leakage, ever*. The imputer, scaler, and SMOTE
are all fit on the training fold only. A pipeline object guarantees
this: when we call .fit(), only the training data is seen.

The common mistake is to impute/scale on the full dataset before
splitting. That leaks the test set's statistics into training and
produces optimistic metrics. We test against this leakage in
tests/test_preprocess.py.

Why median imputation (not mean)?
  Medical features are skewed (insulin, glucose). Mean is pulled by
  outliers; median is robust. It's also easier to defend in a viva:
  "I used the median, which is the feature's typical value when data
  is missing."

Why SMOTE (not class_weight)?
  Both work. SMOTE makes the decision boundary explicit by synthesising
  minority-class points. We report results with SMOTE enabled and note
  class_weight as an alternative in the methodology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import SEED


def build_preprocessor(
    scale: bool = True,
    use_smote: bool = True,
    smote_k_neighbors: int = 5,
) -> ImbPipeline:
    """Compose the preprocessing pipeline.

    Parameters
    ----------
    scale:
        Whether to StandardScaler. XGBoost doesn't need it, but
        logistic regression baselines do.
    use_smote:
        Synthetic Minority Over-sampling. Applied *after* the split, so
        synthetic samples never contaminate the validation fold. This
        is the whole reason we use imblearn.Pipeline rather than
        sklearn's Pipeline.
    smote_k_neighbors:
        How many real minority neighbours each synthetic sample is
        interpolated from. 5 is the standard choice.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if use_smote:
        steps.append(("smote", SMOTE(
            random_state=SEED, k_neighbors=smote_k_neighbors,
        )))
    return ImbPipeline(steps)


def leakage_check(pipeline: ImbPipeline,
                  X_train: pd.DataFrame,
                  X_test: pd.DataFrame) -> None:
    """Sanity check — the scaler's mean_ should match X_train, not the full set.

    Called in tests and optionally in notebooks. If this ever fails,
    the pipeline was fit on data that included the test set, which
    would invalidate every downstream metric.
    """
    if "scale" not in dict(pipeline.steps):
        return
    scaler: StandardScaler = pipeline.named_steps["scale"]
    train_mean = X_train.fillna(X_train.median()).mean().to_numpy()
    full_mean = pd.concat([X_train, X_test]).fillna(
        pd.concat([X_train, X_test]).median()
    ).mean().to_numpy()
    d_train = np.linalg.norm(scaler.mean_ - train_mean)
    d_full = np.linalg.norm(scaler.mean_ - full_mean)
    if d_full < d_train:
        raise RuntimeError(
            "Leakage detected: scaler statistics look like the full "
            "dataset, not the training fold. Check that .fit() was "
            "called on X_train only."
        )
