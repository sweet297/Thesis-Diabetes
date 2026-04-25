"""End-to-end smoke tests.

These are slow-ish (a few seconds each) but catch integration bugs
that unit tests miss — e.g., pipeline steps with incompatible
interfaces, or SHAP not accepting the pipeline's output.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from thesis_diabetes.config import PIMA
from thesis_diabetes.data import _apply_zero_is_missing
from thesis_diabetes.evaluate import compute_metrics
from thesis_diabetes.models import (
    build_logistic_baseline,
    build_random_forest_baseline,
)
from thesis_diabetes.resampling import (
    RESAMPLING_CONDITIONS,
    run_resampling_experiment,
    shap_agreement_matrix,
    shap_spearman_matrix,
)


def _split(df):
    df = _apply_zero_is_missing(df, PIMA)
    X = df[list(PIMA.features)]
    y = df[PIMA.target]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


def test_logistic_baseline_trains_and_predicts(pima_synthetic) -> None:
    X_tr, X_te, y_tr, y_te = _split(pima_synthetic)
    pipe = build_logistic_baseline()
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    assert probs.shape == (len(y_te),)
    assert np.all((probs >= 0) & (probs <= 1))
    m = compute_metrics(y_te.to_numpy(), probs)
    assert m.auc > 0.6


def test_random_forest_baseline_trains_and_predicts(pima_synthetic) -> None:
    X_tr, X_te, y_tr, y_te = _split(pima_synthetic)
    pipe = build_random_forest_baseline()
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    m = compute_metrics(y_te.to_numpy(), probs)
    assert m.auc > 0.6


def test_pipeline_is_deterministic_with_fixed_seed(pima_synthetic) -> None:
    """Two runs with the same seed must yield identical probabilities."""
    X_tr, X_te, y_tr, _ = _split(pima_synthetic)
    p1 = build_logistic_baseline().fit(X_tr, y_tr).predict_proba(X_te)
    p2 = build_logistic_baseline().fit(X_tr, y_tr).predict_proba(X_te)
    np.testing.assert_allclose(p1, p2)


def test_resampling_experiment_runs_all_four_conditions(pima_synthetic) -> None:
    """The core experiment: four resampling conditions, all fit and predict."""
    X_tr, X_te, y_tr, y_te = _split(pima_synthetic)
    feat_names = list(PIMA.features)
    results = run_resampling_experiment(X_tr, y_tr, X_te, y_te, feat_names)

    # All four conditions must be present
    assert set(results.keys()) == set(RESAMPLING_CONDITIONS)

    # Each must have a non-trivial AUC (well above chance on synthetic signal)
    for cond, r in results.items():
        assert r.metrics.auc > 0.6, f"{cond} AUC too low: {r.metrics.auc}"
        assert not r.shap_importance.empty
        # SHAP importance table should have one row per feature
        assert len(r.shap_importance) == len(feat_names)


def test_shap_agreement_diagonal_is_one(pima_synthetic) -> None:
    """A condition must agree perfectly with itself (Jaccard=1, Spearman=1)."""
    X_tr, X_te, y_tr, y_te = _split(pima_synthetic)
    results = run_resampling_experiment(X_tr, y_tr, X_te, y_te,
                                        list(PIMA.features))
    jac = shap_agreement_matrix(results, top_k=3)
    spear = shap_spearman_matrix(results)
    for c in results:
        assert jac.loc[c, c] == 1.0
        assert spear.loc[c, c] == 1.0


def test_shap_agreement_is_symmetric(pima_synthetic) -> None:
    """Pairwise similarity is symmetric: sim(a, b) == sim(b, a)."""
    X_tr, X_te, y_tr, y_te = _split(pima_synthetic)
    results = run_resampling_experiment(X_tr, y_tr, X_te, y_te,
                                        list(PIMA.features))
    jac = shap_agreement_matrix(results, top_k=3)
    conds = list(results.keys())
    for a in conds:
        for b in conds:
            assert jac.loc[a, b] == jac.loc[b, a]
