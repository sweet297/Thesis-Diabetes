"""Cross-dataset generalisation experiment.

This is the thesis's novel contribution. Most Pima papers report
in-distribution AUC and stop. We ask: when an XGBoost model trained
on one population is deployed on another, does it still work?

What we measure:
  - Train-on-Pima, test-on-NHANES and vice versa
  - Per-feature distribution shift (Kolmogorov–Smirnov test)
  - Side-by-side summary statistics

What we do *not* do (and why):
  - We don't re-tune the decision threshold on the target population.
    Doing so would leak target labels into the model's operating
    point, which is unrealistic for true deployment.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
from scipy.stats import ks_2samp

from .evaluate import MetricBundle, bootstrap_metrics, compute_metrics

log = logging.getLogger(__name__)


@dataclass
class CrossDatasetResult:
    train_on: str
    test_on: str
    n_train: int
    n_test: int
    within_metrics: MetricBundle      # performance on held-out from train_on dataset
    cross_metrics: MetricBundle       # performance on test_on dataset
    auc_drop: float = 0.0              # within_auc - cross_auc (positive = degradation)
    per_feature_ks: dict = field(default_factory=dict)


def covariate_shift(X_a: pd.DataFrame, X_b: pd.DataFrame) -> pd.DataFrame:
    """Per-feature Kolmogorov–Smirnov test comparing two distributions.

    The KS statistic is the maximum difference between the two empirical
    CDFs. A small p-value means "these come from different distributions"
    — which is exactly the covariate shift we want to measure.
    """
    rows = []
    for col in X_a.columns:
        if col not in X_b.columns:
            continue
        a = X_a[col].dropna()
        b = X_b[col].dropna()
        stat, p = ks_2samp(a, b)
        rows.append({
            "feature": col,
            "ks_statistic": float(stat),
            "p_value": float(p),
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "std_a": float(a.std()),
            "std_b": float(b.std()),
        })
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)


def transfer_experiment(pipeline_builder,
                        X_train: pd.DataFrame, y_train: pd.Series,
                        X_test_within: pd.DataFrame, y_test_within: pd.Series,
                        X_test_cross: pd.DataFrame, y_test_cross: pd.Series,
                        train_name: str, test_name: str) -> CrossDatasetResult:
    """Fit on one dataset, evaluate on held-out within and full cross."""
    pipe = pipeline_builder()
    pipe.fit(X_train, y_train)

    prob_within = pipe.predict_proba(X_test_within)[:, 1]
    prob_cross = pipe.predict_proba(X_test_cross)[:, 1]

    # Choose operating threshold on the within-dataset hold-out
    within_point = compute_metrics(y_test_within.to_numpy(), prob_within)
    threshold = within_point.threshold

    # Apply the SAME threshold to cross-dataset predictions — this
    # simulates real deployment, where you can't re-tune on the target.
    within = bootstrap_metrics(y_test_within.to_numpy(), prob_within,
                               threshold=threshold)
    cross = bootstrap_metrics(y_test_cross.to_numpy(), prob_cross,
                              threshold=threshold)

    # Diagnose WHY any performance drop happened
    ks_df = covariate_shift(X_train, X_test_cross)
    ks = {row["feature"]: {"ks_statistic": row["ks_statistic"],
                            "p_value": row["p_value"]}
          for _, row in ks_df.iterrows()}

    return CrossDatasetResult(
        train_on=train_name, test_on=test_name,
        n_train=len(X_train), n_test=len(X_test_cross),
        within_metrics=within, cross_metrics=cross,
        auc_drop=within.auc - cross.auc,
        per_feature_ks=ks,
    )
