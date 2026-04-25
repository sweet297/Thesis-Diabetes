"""Tests for evaluate.py — metric math, bootstrap CIs, threshold selection."""
from __future__ import annotations

import numpy as np
import pytest

from thesis_diabetes.evaluate import (
    bootstrap_metrics,
    compute_metrics,
    youden_threshold,
)


def test_perfect_classifier_yields_auc_1() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m.auc == pytest.approx(1.0)
    assert m.sensitivity == pytest.approx(1.0)
    assert m.specificity == pytest.approx(1.0)
    assert m.brier < 0.1


def test_random_classifier_yields_auc_around_0_5() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 1000)
    y_prob = rng.uniform(0, 1, 1000)
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    # Finite-sample noise; accept a generous band around 0.5
    assert 0.4 < m.auc < 0.6


def test_youden_threshold_returns_value_in_range() -> None:
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 500)
    y_prob = np.clip(0.3 + 0.4 * y_true + rng.normal(0, 0.15, 500), 0, 1)
    t = youden_threshold(y_true, y_prob)
    assert 0.0 <= t <= 1.0


def test_bootstrap_produces_ci_containing_point_estimate() -> None:
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 400)
    y_prob = np.clip(0.3 + 0.4 * y_true + rng.normal(0, 0.2, 400), 0, 1)
    m = bootstrap_metrics(y_true, y_prob, threshold=0.5, n_bootstrap=200)
    assert m.auc_ci[0] <= m.auc <= m.auc_ci[1]
    assert m.sensitivity_ci[0] <= m.sensitivity <= m.sensitivity_ci[1]
    assert m.specificity_ci[0] <= m.specificity <= m.specificity_ci[1]


def test_bootstrap_ci_width_shrinks_with_more_data() -> None:
    """More data → tighter CI. Basic sanity check on the bootstrap."""
    rng = np.random.default_rng(3)
    def width(n: int) -> float:
        y_true = rng.integers(0, 2, n)
        y_prob = np.clip(0.3 + 0.4 * y_true + rng.normal(0, 0.2, n), 0, 1)
        m = bootstrap_metrics(y_true, y_prob, threshold=0.5, n_bootstrap=200)
        return m.auc_ci[1] - m.auc_ci[0]

    small = width(100)
    large = width(2000)
    assert large < small
