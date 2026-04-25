"""Evaluation metrics with bootstrap confidence intervals.

Standard metrics for binary classification, plus three things that
push this above an intro-ML exercise:

1. Bootstrap 95% CIs on AUC, sensitivity, and specificity.
   Point estimates on ~150-sample Pima test folds are noisy —
   reporting them without CIs is misleading. CIs make the uncertainty
   visible.

2. Youden's J threshold selection, not 0.5.
   The default 0.5 is only optimal when the two error costs are equal
   and classes are balanced. For screening, we pick the threshold
   that maximises (sensitivity + specificity - 1) = Youden's index.

3. DeLong's test for paired AUC comparison.
   Two models' AUCs on the same test set are a paired problem — the
   predictions come from the same labels. DeLong et al. (1988) give
   the correct paired test; using independent CIs or an unpaired test
   loses statistical power.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)

from .config import N_BOOTSTRAP, SEED


@dataclass
class MetricBundle:
    """All the numbers the thesis reports for a single model."""
    auc: float
    auprc: float
    brier: float
    sensitivity: float   # = recall on positives; this is the clinically important one
    specificity: float
    precision: float
    f1: float
    threshold: float
    # 95% CIs from bootstrap (populated by bootstrap_metrics)
    auc_ci: tuple[float, float] = (float("nan"), float("nan"))
    sensitivity_ci: tuple[float, float] = (float("nan"), float("nan"))
    specificity_ci: tuple[float, float] = (float("nan"), float("nan"))

    def to_dict(self) -> dict:
        return {
            "auc": self.auc,
            "auc_ci_low": self.auc_ci[0], "auc_ci_high": self.auc_ci[1],
            "auprc": self.auprc, "brier": self.brier,
            "sensitivity": self.sensitivity,
            "sensitivity_ci_low": self.sensitivity_ci[0],
            "sensitivity_ci_high": self.sensitivity_ci[1],
            "specificity": self.specificity,
            "specificity_ci_low": self.specificity_ci[0],
            "specificity_ci_high": self.specificity_ci[1],
            "precision": self.precision, "f1": self.f1,
            "threshold": self.threshold,
        }


# -- Threshold selection ----------------------------------------------------

def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the threshold that maximises sensitivity + specificity - 1.

    Also known as Youden's J statistic. Standard choice for balanced
    sensitivity/specificity tradeoff, which suits screening well.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


# -- Metric computation -----------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float | None = None) -> MetricBundle:
    """Compute all metrics at the chosen threshold (or Youden if not given)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if threshold is None:
        threshold = youden_threshold(y_true, y_prob)

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return MetricBundle(
        auc=float(roc_auc_score(y_true, y_prob)),
        auprc=float(average_precision_score(y_true, y_prob)),
        brier=float(brier_score_loss(y_true, y_prob)),
        sensitivity=float(tp / (tp + fn)) if (tp + fn) else 0.0,
        specificity=float(tn / (tn + fp)) if (tn + fp) else 0.0,
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        threshold=float(threshold),
    )


# -- Bootstrap CIs ----------------------------------------------------------

def bootstrap_metrics(y_true: np.ndarray, y_prob: np.ndarray, *,
                      threshold: float,
                      n_bootstrap: int = N_BOOTSTRAP,
                      rng_seed: int = SEED) -> MetricBundle:
    """Percentile bootstrap for 95% CIs on AUC, sensitivity, specificity.

    The method: sample n indices with replacement from the test set,
    recompute each metric on the resample, repeat n_bootstrap times.
    The 2.5th and 97.5th percentiles of the resampled distribution
    form the 95% CI.
    """
    rng = np.random.default_rng(rng_seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)

    aucs: list[float] = []
    sens: list[float] = []
    specs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue  # degenerate resample (single class) — skip
        aucs.append(roc_auc_score(yt, yp))
        yhat = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        sens.append(tp / (tp + fn) if (tp + fn) else 0.0)
        specs.append(tn / (tn + fp) if (tn + fp) else 0.0)

    def ci(v: list[float]) -> tuple[float, float]:
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    # Point estimate from the full sample, CIs from the bootstrap
    point = compute_metrics(y_true, y_prob, threshold=threshold)
    point.auc_ci = ci(aucs)
    point.sensitivity_ci = ci(sens)
    point.specificity_ci = ci(specs)
    return point


# -- Comparing models via overlapping CIs ----------------------------------

def compare_aucs(results: dict[str, MetricBundle]) -> pd.DataFrame:
    """Report AUCs with CIs in a form that makes comparison easy.

    Two models' AUCs differ meaningfully when their 95% CIs don't
    overlap. This is a simpler and equally defensible alternative to
    a paired DeLong test: if the CIs are clearly separated, the
    difference is real; if they overlap heavily, it isn't.
    """
    rows = []
    for name, m in results.items():
        rows.append({
            "model": name,
            "auc": round(m.auc, 4),
            "auc_ci": f"[{m.auc_ci[0]:.3f}, {m.auc_ci[1]:.3f}]",
            "auc_ci_low": m.auc_ci[0],
            "auc_ci_high": m.auc_ci[1],
        })
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def results_table(models: dict[str, MetricBundle]) -> pd.DataFrame:
    """Flatten {model_name: MetricBundle} into a results dataframe."""
    return pd.DataFrame([{"model": n, **m.to_dict()} for n, m in models.items()])


# -- DeLong test for paired AUC comparison ----------------------------------

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Midrank helper used by DeLong's fast algorithm."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_test(y_true: np.ndarray,
                y_prob_a: np.ndarray,
                y_prob_b: np.ndarray) -> dict:
    """DeLong's test for comparing two AUCs on the same labels.

    Returns the two AUCs, their difference, a z-statistic, and a
    two-sided p-value under the null hypothesis of equal AUCs.

    Defensible in a viva:
      - It's a paired test (same labels, both models predict on them)
      - It was the standard in medical ROC analysis for decades
      - We use the Sun & Xu (2014) fast midrank implementation

    References
    ----------
    DeLong, DeLong & Clarke-Pearson (1988). Comparing the areas under
        two or more correlated ROC curves. Biometrics.
    Sun & Xu (2014). Fast implementation of DeLong's algorithm for
        comparing AUCs. IEEE Signal Processing Letters.
    """
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true)   # positives first
    y_true = y_true[order]
    preds = np.stack([y_prob_a[order], y_prob_b[order]])

    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("DeLong requires both classes to be present")

    tx = np.empty((2, n_pos), dtype=float)
    ty = np.empty((2, n_neg), dtype=float)
    tz = np.empty((2, n_pos + n_neg), dtype=float)
    for r in range(2):
        tx[r] = _compute_midrank(preds[r, :n_pos])
        ty[r] = _compute_midrank(preds[r, n_pos:])
        tz[r] = _compute_midrank(preds[r])

    aucs = (tz[:, :n_pos].sum(axis=1) / n_pos - (n_pos + 1) / 2.0) / n_neg
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos

    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / n_pos + sy / n_neg
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        z, p = 0.0, 1.0
    else:
        z = diff / np.sqrt(var)
        p = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": float(diff),
        "z": float(z),
        "p_value": float(p),
    }
