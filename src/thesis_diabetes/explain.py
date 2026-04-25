"""SHAP explainability.

SHAP (SHapley Additive exPlanations) decomposes each prediction into
contributions from each feature, based on cooperative game theory.
It's the current standard for explaining tree ensembles.

We use it for two things in the thesis:
  1. Globally — which features are most important on average?
     (mean |SHAP value| per feature, ranked)
  2. Locally — for a single patient's prediction, what pushed it
     toward positive or negative?
     (SHAP waterfall plot in the notebooks)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline as ImbPipeline


def _extract_final_estimator_and_X(pipeline: ImbPipeline, X: pd.DataFrame):
    """Push X through every preprocessing step to get what the model sees.

    SHAP's TreeExplainer needs the transformed feature matrix, not the
    raw dataframe. We replay the pipeline's transforms manually,
    skipping any resampler (SMOTE, random undersampler, etc.) since
    resamplers only act at fit time and have no .transform() method.
    """
    X_t = X.copy()
    final = None
    for name, step in pipeline.steps:
        if name == "clf":
            final = step
            break
        # Skip anything without a .transform() method — that's how we
        # identify resamplers generically, no matter what name the
        # pipeline uses for the step.
        if not hasattr(step, "transform"):
            continue
        X_t = step.transform(X_t)
    if final is None:
        raise ValueError("pipeline has no 'clf' step")
    return final, X_t


def explain(pipeline: ImbPipeline, X: pd.DataFrame,
            feature_names: list[str]) -> shap.Explanation:
    """Compute SHAP values for a fitted pipeline on a feature matrix."""
    model, X_t = _extract_final_estimator_and_X(pipeline, X)
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer(X_t)
    except ValueError as err:
        # SHAP TreeExplainer currently fails on some XGBoost 3.x model dumps
        # due to base_score string parsing. Fall back to model-agnostic SHAP.
        X_bg = X_t[: min(200, len(X_t))]

        def _predict_positive(data):
            proba = model.predict_proba(data)
            return proba[:, 1] if proba.ndim == 2 else proba

        explainer = shap.Explainer(_predict_positive, X_bg)
        values = explainer(X_t)

    values.feature_names = list(feature_names)
    return values


def importance_table(values: shap.Explanation) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value."""
    arr = np.abs(values.values)
    if arr.ndim == 3:  # some SHAP versions return (n, p, n_classes)
        arr = arr[:, :, 1]
    s = pd.Series(arr.mean(axis=0), index=values.feature_names)
    df = s.sort_values(ascending=False).to_frame("mean_abs_shap")
    df["rank"] = range(1, len(df) + 1)
    return df.reset_index().rename(columns={"index": "feature"})
