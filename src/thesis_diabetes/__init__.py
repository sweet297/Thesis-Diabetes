"""SMOTE + XGBoost + SHAP for diabetes prediction — an honest evaluation.

Research question: The SMOTE+XGBoost+SHAP pipeline is a common default
in diabetes prediction. Does SMOTE actually help XGBoost here, and
does it change what SHAP says the most important features are?

Public API — notebooks can write clean imports:

    from thesis_diabetes import (
        load_pima, load_nhanes,
        tune_xgboost, run_resampling_experiment,
        compute_metrics, bootstrap_metrics,
        explain, importance_table,
    )
"""
from .config import (
    DEFAULT_TRAIN,
    FIGURES_DIR,
    MODELS_DIR,
    NHANES,
    PIMA,
    RESULTS_DIR,
    SEED,
    TrainConfig,
)
from .cross_dataset import (
    CrossDatasetResult,
    covariate_shift,
    transfer_experiment,
)
from .data import load_nhanes, load_pima, to_shared_schema
from .evaluate import (
    MetricBundle,
    bootstrap_metrics,
    compare_aucs,
    compute_metrics,
    results_table,
    youden_threshold,
)
from .explain import explain, importance_table
from .fairness import (
    attach_subgroups,
    disparity_report,
    max_disparity,
    subgroup_metrics,
)
from .models import (
    TunedModel,
    build_logistic_baseline,
    build_random_forest_baseline,
    calibrate,
    tune_xgboost,
)
from .preprocess import build_preprocessor, leakage_check
from .resampling import (
    RESAMPLING_CONDITIONS,
    ConditionResult,
    combined_shap_table,
    jaccard_topk,
    performance_table,
    run_resampling_experiment,
    shap_agreement_matrix,
    shap_spearman_matrix,
    spearman_rank_corr,
)

__version__ = "1.0.0"

__all__ = [
    # config
    "SEED", "PIMA", "NHANES", "DEFAULT_TRAIN", "TrainConfig",
    "MODELS_DIR", "FIGURES_DIR", "RESULTS_DIR",
    # data
    "load_pima", "load_nhanes", "to_shared_schema",
    # preprocess
    "build_preprocessor", "leakage_check",
    # models
    "build_logistic_baseline", "build_random_forest_baseline",
    "tune_xgboost", "calibrate", "TunedModel",
    # evaluate
    "MetricBundle", "compute_metrics", "bootstrap_metrics",
    "youden_threshold", "compare_aucs", "results_table",
    # explain
    "explain", "importance_table",
    # resampling (the thesis's central experiment)
    "RESAMPLING_CONDITIONS", "ConditionResult", "run_resampling_experiment",
    "performance_table", "shap_agreement_matrix", "shap_spearman_matrix",
    "combined_shap_table", "jaccard_topk", "spearman_rank_corr",
    # fairness
    "attach_subgroups", "subgroup_metrics", "disparity_report", "max_disparity",
    # cross-dataset (secondary validation)
    "transfer_experiment", "covariate_shift", "CrossDatasetResult",
]
