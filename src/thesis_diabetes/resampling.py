"""Resampling comparison — the thesis's central experiment.

Research gap: SMOTE + XGBoost + SHAP is a widely published pipeline
for diabetes prediction, but published work rarely asks:

  1. Does SMOTE actually improve XGBoost's performance, or is XGBoost
     robust enough to class imbalance that SMOTE is unnecessary?

  2. If SMOTE does change the model, does it change what SHAP says
     the most important features are? A pipeline where "top feature"
     depends on the resampling choice is a problem for clinical
     interpretability.

This module runs the controlled experiment:
  - Fit XGBoost under four resampling conditions:
      A) No resampling (baseline)
      B) SMOTE (the literature's default)
      C) scale_pos_weight (XGBoost's native imbalance handling)
      D) Random undersampling of the majority class
  - For each condition, compute:
      - Test-set AUC with bootstrap 95% CI
      - Brier score (calibration)
      - Top-k SHAP feature ranking
  - Compare:
      - Performance differences (overlap of CIs)
      - Calibration differences
      - Rank agreement of SHAP top-5 features (Jaccard + Spearman)

These three views together let the thesis make a defensible claim
about when SMOTE is worth using and when it's not.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from .config import SEED
from .evaluate import MetricBundle, bootstrap_metrics, compute_metrics
from .explain import explain, importance_table

log = logging.getLogger(__name__)


# The four resampling conditions to compare.
RESAMPLING_CONDITIONS: tuple[str, ...] = (
    "none",           # no resampling — baseline
    "smote",          # SMOTE (literature default)
    "scale_pos",      # XGBoost's scale_pos_weight
    "undersample",    # Random undersampling of majority class
)


@dataclass
class ConditionResult:
    """Results for one resampling condition."""
    condition: str
    estimator: ImbPipeline
    metrics: MetricBundle
    shap_importance: pd.DataFrame = field(default_factory=pd.DataFrame)


# -- Pipeline builders ------------------------------------------------------

def _build_pipeline(condition: str, pos_weight: float,
                    xgb_params: dict | None = None) -> ImbPipeline:
    """Build an XGBoost pipeline for one resampling condition.

    All four conditions share the same imputer and XGBoost. The
    difference is only in the resampling step (or lack of it).
    """
    xgb_params = xgb_params or {}
    steps = [("impute", SimpleImputer(strategy="median"))]

    if condition == "smote":
        steps.append(("resample", SMOTE(random_state=SEED, k_neighbors=5)))
        spw = 1.0
    elif condition == "undersample":
        steps.append(("resample", RandomUnderSampler(random_state=SEED)))
        spw = 1.0
    elif condition == "scale_pos":
        # No resampling in the pipeline; let XGBoost handle imbalance
        # internally via scale_pos_weight = n_negatives / n_positives.
        spw = float(pos_weight)
    elif condition == "none":
        spw = 1.0
    else:
        raise ValueError(f"unknown condition: {condition}")

    # Use a reasonable fixed XGBoost config. We're not tuning here —
    # the point is to isolate the effect of resampling, not of
    # hyperparameters. Reuse results from tune_xgboost() if available.
    default_xgb = {
        "n_estimators": 300, "max_depth": 5, "learning_rate": 0.08,
        "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3,
        "reg_lambda": 1.0,
    }
    default_xgb.update(xgb_params)

    steps.append(("clf", XGBClassifier(
        **default_xgb,
        scale_pos_weight=spw,
        random_state=SEED, eval_metric="logloss",
        tree_method="hist", n_jobs=-1,
    )))
    return ImbPipeline(steps)


# -- Main experiment --------------------------------------------------------

def run_resampling_experiment(X_train: pd.DataFrame, y_train: pd.Series,
                              X_test: pd.DataFrame, y_test: pd.Series,
                              feature_names: list[str],
                              xgb_params: dict | None = None
                              ) -> dict[str, ConditionResult]:
    """Fit XGBoost under all four resampling conditions and collect results."""
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    log.info("scale_pos_weight = %.2f (from training class balance)", pos_weight)

    results: dict[str, ConditionResult] = {}
    for cond in RESAMPLING_CONDITIONS:
        log.info("Fitting condition: %s", cond)
        pipe = _build_pipeline(cond, pos_weight=pos_weight, xgb_params=xgb_params)
        pipe.fit(X_train, y_train)

        probs = pipe.predict_proba(X_test)[:, 1]
        point = compute_metrics(y_test.to_numpy(), probs)
        metrics = bootstrap_metrics(y_test.to_numpy(), probs,
                                    threshold=point.threshold)

        # SHAP importance on the test set — same data for every
        # condition so rankings are directly comparable.
        shap_vals = explain(pipe, X_test, feature_names)
        importance = importance_table(shap_vals)

        results[cond] = ConditionResult(
            condition=cond,
            estimator=pipe,
            metrics=metrics,
            shap_importance=importance,
        )

    return results


# -- Cross-condition analysis ----------------------------------------------

def performance_table(results: dict[str, ConditionResult]) -> pd.DataFrame:
    """Side-by-side table with AUC + CIs + calibration for each condition."""
    rows = []
    for cond, r in results.items():
        rows.append({
            "condition": cond,
            "auc": r.metrics.auc,
            "auc_ci": f"[{r.metrics.auc_ci[0]:.3f}, {r.metrics.auc_ci[1]:.3f}]",
            "sensitivity": r.metrics.sensitivity,
            "specificity": r.metrics.specificity,
            "brier": r.metrics.brier,
            "threshold": r.metrics.threshold,
        })
    return pd.DataFrame(rows)


def jaccard_topk(a: list[str], b: list[str]) -> float:
    """Jaccard similarity between two sets: |A ∩ B| / |A ∪ B|."""
    sa, sb = set(a), set(b)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def spearman_rank_corr(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation between two feature-ranking series.

    Both series must be indexed by feature name and contain ranks
    (1 = most important). Features present in one but not the other
    are treated as rank = max+1 in the missing series.
    """
    all_feats = sorted(set(a.index) | set(b.index))
    max_rank = max(a.max() if len(a) else 0, b.max() if len(b) else 0) + 1
    va = pd.Series({f: a.get(f, max_rank) for f in all_feats})
    vb = pd.Series({f: b.get(f, max_rank) for f in all_feats})
    return float(va.corr(vb, method="spearman"))


def shap_agreement_matrix(results: dict[str, ConditionResult],
                          top_k: int = 5) -> pd.DataFrame:
    """Jaccard similarity of top-k SHAP features between every pair of conditions."""
    conds = list(results.keys())
    topk_sets = {c: results[c].shap_importance.head(top_k)["feature"].tolist()
                 for c in conds}
    mat = pd.DataFrame(index=conds, columns=conds, dtype=float)
    for a in conds:
        for b in conds:
            mat.loc[a, b] = jaccard_topk(topk_sets[a], topk_sets[b])
    return mat


def shap_spearman_matrix(results: dict[str, ConditionResult]) -> pd.DataFrame:
    """Spearman rank correlation of full SHAP rankings between every pair."""
    conds = list(results.keys())
    ranks = {c: results[c].shap_importance.set_index("feature")["rank"]
             for c in conds}
    mat = pd.DataFrame(index=conds, columns=conds, dtype=float)
    for a in conds:
        for b in conds:
            mat.loc[a, b] = spearman_rank_corr(ranks[a], ranks[b])
    return mat


def combined_shap_table(results: dict[str, ConditionResult]) -> pd.DataFrame:
    """Wide table: one row per feature, one rank column per condition."""
    frames = []
    for cond, r in results.items():
        df = r.shap_importance.set_index("feature")[["rank"]].rename(
            columns={"rank": f"rank_{cond}"}
        )
        frames.append(df)
    out = pd.concat(frames, axis=1).reset_index()
    # Sort by the 'none' condition for stable reading order
    sort_col = "rank_none" if "rank_none" in out.columns else out.columns[1]
    return out.sort_values(sort_col)
