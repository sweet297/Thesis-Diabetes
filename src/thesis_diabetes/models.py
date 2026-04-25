"""Model training: XGBoost + baselines + probability calibration.

We report three models so the thesis has context:
  - Logistic regression (linear baseline — what a clinician would use)
  - Random forest (non-linear, no boosting)
  - XGBoost (the proposed method)

Reporting only XGBoost's numbers is misleading: reviewers want to know
if the gradient boosting actually helps or if a simple model gets 95%
of the way there. Our experiments answer that honestly.

Hyperparameter search uses sklearn's RandomizedSearchCV — well known,
easy to explain, reproducible with a fixed random_state. For an
undergraduate thesis this is more defensible than Bayesian methods
like Optuna, which require explaining the TPE sampler.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from .config import N_CV_FOLDS, N_SEARCH_ITER, SEED
from .preprocess import build_preprocessor

log = logging.getLogger(__name__)


@dataclass
class TunedModel:
    """Container bundling a fitted estimator with provenance."""
    name: str
    estimator: Any
    best_params: dict
    cv_auc_mean: float
    cv_auc_std: float

    def save(self, path: Path) -> None:
        import joblib
        joblib.dump(self.estimator, path)
        meta = {
            "name": self.name,
            "best_params": self.best_params,
            "cv_auc_mean": float(self.cv_auc_mean),
            "cv_auc_std": float(self.cv_auc_std),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


# -- Baselines --------------------------------------------------------------

def build_logistic_baseline(use_smote: bool = True) -> ImbPipeline:
    """L2-regularised logistic regression in the full preprocessing pipeline."""
    pipe = build_preprocessor(use_smote=use_smote, scale=True)
    pipe.steps.append(("clf", LogisticRegression(
        max_iter=1000, random_state=SEED,
    )))
    return pipe


def build_random_forest_baseline(use_smote: bool = True) -> ImbPipeline:
    """Random forest with 300 trees. No scaling needed (trees are invariant)."""
    pipe = build_preprocessor(use_smote=use_smote, scale=False)
    pipe.steps.append(("clf", RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1,
    )))
    return pipe


# -- XGBoost with randomised search ----------------------------------------

# Search distributions for the seven hyperparameters that matter most.
# Using scipy.stats distributions so RandomizedSearchCV samples from
# them directly — simpler and better than a discrete grid.
_XGB_SEARCH_SPACE: dict[str, Any] = {
    "clf__n_estimators":      randint(100, 600),
    "clf__max_depth":         randint(3, 10),
    "clf__learning_rate":     loguniform(1e-3, 3e-1),
    "clf__subsample":         uniform(0.5, 0.5),       # sample in [0.5, 1.0]
    "clf__colsample_bytree":  uniform(0.5, 0.5),
    "clf__min_child_weight":  randint(1, 10),
    "clf__reg_lambda":        loguniform(1e-3, 10.0),
}


def tune_xgboost(X: np.ndarray, y: np.ndarray, *,
                 n_iter: int = N_SEARCH_ITER,
                 use_smote: bool = True) -> TunedModel:
    """Randomised hyperparameter search, then refit best model on full train."""
    pipe = build_preprocessor(use_smote=use_smote, scale=False)
    pipe.steps.append(("clf", XGBClassifier(
        random_state=SEED, eval_metric="logloss",
        tree_method="hist", n_jobs=-1,
    )))

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        pipe, _XGB_SEARCH_SPACE,
        n_iter=n_iter, cv=cv, scoring="roc_auc",
        random_state=SEED, n_jobs=1, refit=True,
    )
    log.info("Starting RandomizedSearchCV with %d iterations", n_iter)
    search.fit(X, y)

    # Extract the CV std for the best configuration
    idx = search.best_index_
    cv_std = float(search.cv_results_["std_test_score"][idx])

    log.info("Best CV AUC: %.4f (+/- %.4f)", search.best_score_, cv_std)

    # Strip the "clf__" prefix from best_params for readable reporting
    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return TunedModel(
        name="xgboost",
        estimator=search.best_estimator_,
        best_params=best,
        cv_auc_mean=float(search.best_score_),
        cv_auc_std=cv_std,
    )


# -- Calibration ------------------------------------------------------------

def calibrate(model, X_cal: np.ndarray, y_cal: np.ndarray,
              method: str = "isotonic"):
    """Post-hoc probability calibration on a held-out set.

    XGBoost's raw probabilities are often miscalibrated (a predicted
    0.8 may not correspond to 80% positives). For clinical screening,
    miscalibration matters. Isotonic works well with enough data;
    'sigmoid' (Platt scaling) is a safer alternative when n < 1000.
    """
    cal = CalibratedClassifierCV(model, method=method, cv="prefit")
    cal.fit(X_cal, y_cal)
    return cal
