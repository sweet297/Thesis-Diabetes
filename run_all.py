"""Run the full thesis pipeline end-to-end from the command line.

Usage:
    python run_all.py              # runs everything
    python run_all.py --skip-nhanes  # Pima only (useful if NHANES not yet downloaded)
    python run_all.py --quick      # smaller search, smaller bootstrap — for debugging

Produces:
    - outputs/results/*.csv        — metric tables
    - outputs/figures/*.png, *.pdf — all thesis figures
    - models/*.joblib              — fitted models

This duplicates what the three notebooks do, but without Jupyter. It's
useful for CI, for reviewers reproducing results, and for you when
you just want to rerun everything after a code change.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure this script always uses the local source tree (src/) even if a
# non-editable package is installed in site-packages.
_REPO_ROOT = Path(__file__).resolve().parent
_SRC = _REPO_ROOT / "src"
if _SRC.exists():
    sys.path.insert(0, str(_SRC))

import pandas as pd
from sklearn.model_selection import train_test_split

from thesis_diabetes import (
    DEFAULT_TRAIN,
    MODELS_DIR,
    NHANES,
    PIMA,
    RESULTS_DIR,
    SEED,
    attach_subgroups,
    bootstrap_metrics,
    build_logistic_baseline,
    build_random_forest_baseline,
    calibrate,
    combined_shap_table,
    compute_metrics,
    disparity_report,
    load_nhanes,
    load_pima,
    max_disparity,
    performance_table,
    run_resampling_experiment,
    shap_agreement_matrix,
    shap_spearman_matrix,
    tune_xgboost,
)
from thesis_diabetes.plots import (
    auc_forest_plot,
    calibration_plot,
    pr_comparison,
    roc_comparison,
    shap_agreement_heatmap,
    shap_importance_plot,
    subgroup_forest_plot,
)

log = logging.getLogger("run_all")


def _stage_pima_baseline(n_search_iter: int) -> dict:
    """Notebook 01 equivalent — tune XGBoost on Pima, report metrics."""
    log.info("=" * 60)
    log.info("STAGE 1 — Pima baseline (LogReg, RF, XGBoost)")
    log.info("=" * 60)

    df = load_pima()
    X = df[list(PIMA.features)]
    y = df[PIMA.target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=DEFAULT_TRAIN.test_size,
        stratify=y, random_state=SEED,
    )
    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_train, y_train, test_size=DEFAULT_TRAIN.val_size,
        stratify=y_train, random_state=SEED,
    )

    models = {
        "LogReg": build_logistic_baseline().fit(X_tr, y_tr),
        "RandomForest": build_random_forest_baseline().fit(X_tr, y_tr),
    }
    tuned = tune_xgboost(X_tr, y_tr, n_iter=n_search_iter, use_smote=True)
    tuned.save(MODELS_DIR / "xgboost_pima.joblib")
    (RESULTS_DIR / "pima_best_xgb_params.json").write_text(
        json.dumps(tuned.best_params, indent=2)
    )
    models["XGBoost"] = tuned.estimator
    models["XGBoost+Cal"] = calibrate(models["XGBoost"], X_cal, y_cal,
                                       method="isotonic")

    probs = {n: m.predict_proba(X_test)[:, 1] for n, m in models.items()}
    rows = []
    for name, p in probs.items():
        point = compute_metrics(y_test.to_numpy(), p)
        m = bootstrap_metrics(y_test.to_numpy(), p, threshold=point.threshold)
        rows.append({"model": name, **m.to_dict()})
    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "pima_test_metrics.csv", index=False)

    curves = {n: (y_test.to_numpy(), p) for n, p in probs.items()}
    roc_comparison(curves, "Pima — ROC curves (test set)", "pima_roc")
    pr_comparison(curves, "Pima — Precision-Recall (test set)", "pima_pr")
    calibration_plot(
        {"XGBoost (raw)": (y_test.to_numpy(), probs["XGBoost"]),
         "XGBoost (calibrated)": (y_test.to_numpy(), probs["XGBoost+Cal"])},
        "Pima — Calibration (before vs. after isotonic)",
        "pima_calibration",
    )
    auc_forest_plot(results_df, "Pima — AUC comparison (95% CI)",
                    "pima_auc_forest")

    log.info("Stage 1 results:\n%s",
             results_df[["model", "auc", "auc_ci_low",
                         "auc_ci_high", "brier"]].round(4))
    return {"X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test,
            "xgb_params": tuned.best_params}


def _stage_resampling(ctx: dict, dataset: str, feature_names: list[str]) -> None:
    """Notebook 02/03 equivalent — four-condition resampling experiment."""
    log.info("=" * 60)
    log.info("STAGE 2 — Resampling comparison on %s", dataset.upper())
    log.info("=" * 60)

    results = run_resampling_experiment(
        ctx["X_train"], ctx["y_train"], ctx["X_test"], ctx["y_test"],
        feature_names=feature_names,
        xgb_params=ctx.get("xgb_params"),
    )

    perf = performance_table(results)
    perf.to_csv(RESULTS_DIR / f"{dataset}_resampling_performance.csv", index=False)
    log.info("%s resampling performance:\n%s", dataset, perf.round(4))

    forest_df = pd.DataFrame([
        {"condition": c, "auc": r.metrics.auc,
         "auc_ci_low": r.metrics.auc_ci[0],
         "auc_ci_high": r.metrics.auc_ci[1]}
        for c, r in results.items()
    ])
    auc_forest_plot(forest_df,
                    f"{dataset.upper()} — AUC by resampling strategy (95% CI)",
                    f"{dataset}_resampling_auc_forest")

    cal_curves = {
        c: (ctx["y_test"].to_numpy(), r.estimator.predict_proba(ctx["X_test"])[:, 1])
        for c, r in results.items()
    }
    calibration_plot(cal_curves,
                     f"{dataset.upper()} — Calibration by resampling strategy",
                     f"{dataset}_resampling_calibration")

    combined_shap_table(results).to_csv(
        RESULTS_DIR / f"{dataset}_resampling_shap_ranks.csv", index=False,
    )
    for cond, r in results.items():
        r.shap_importance.to_csv(
            RESULTS_DIR / f"{dataset}_shap_importance_{cond}.csv", index=False,
        )
        shap_importance_plot(r.shap_importance,
                             f"{dataset.upper()} — SHAP importance ({cond})",
                             f"{dataset}_shap_importance_{cond}")

    jac = shap_agreement_matrix(results, top_k=5)
    spear = shap_spearman_matrix(results)
    jac.to_csv(RESULTS_DIR / f"{dataset}_shap_jaccard_top5.csv")
    spear.to_csv(RESULTS_DIR / f"{dataset}_shap_spearman.csv")
    shap_agreement_heatmap(jac,
        f"{dataset.upper()} — Top-5 SHAP feature agreement (Jaccard)",
        f"{dataset}_shap_jaccard_top5")
    shap_agreement_heatmap(spear,
        f"{dataset.upper()} — SHAP rank correlation (Spearman)",
        f"{dataset}_shap_spearman")

    ctx["results"] = results


def _stage_nhanes_and_fairness(n_search_iter: int) -> None:
    """Notebook 03 equivalent — replicate on NHANES and run fairness analysis."""
    log.info("=" * 60)
    log.info("STAGE 3 — NHANES replication and fairness")
    log.info("=" * 60)

    df = load_nhanes()
    df = attach_subgroups(df)

    X = df[list(NHANES.features)]
    y = df[NHANES.target]
    subgroup_cols = [c for c in ["age_band", "sex_label", "ethnicity_label"]
                     if c in df.columns]
    X_train, X_test, y_train, y_test, sg_train, sg_test = train_test_split(
        X, y, df[subgroup_cols],
        test_size=DEFAULT_TRAIN.test_size, stratify=y, random_state=SEED,
    )

    ctx = {"X_train": X_train, "y_train": y_train,
           "X_test": X_test, "y_test": y_test}
    _stage_resampling(ctx, "nhanes", list(NHANES.features))

    # Fairness analysis on the best-performing condition
    results = ctx["results"]
    best_cond = max(results.items(), key=lambda kv: kv[1].metrics.auc)[0]
    best = results[best_cond]
    best_probs = best.estimator.predict_proba(X_test)[:, 1]
    threshold = best.metrics.threshold

    log.info("Fairness analysis on best condition: %s (AUC=%.3f)",
             best_cond, best.metrics.auc)

    report = disparity_report(
        y_test.to_numpy(), best_probs,
        sg_test.reset_index(drop=True),
        threshold=threshold,
        subgroup_cols=subgroup_cols,
    )
    for dim, tbl in report.items():
        tbl.to_csv(RESULTS_DIR / f"nhanes_fairness_{dim}.csv", index=False)
        if "auc" in tbl.columns and tbl.dropna(subset=["auc"]).shape[0] >= 2:
            subgroup_forest_plot(tbl, "sensitivity",
                f"NHANES — Sensitivity by {dim} ({best_cond} model)",
                f"nhanes_fairness_{dim}_sensitivity")
            subgroup_forest_plot(tbl, "auc",
                f"NHANES — AUC by {dim} ({best_cond} model)",
                f"nhanes_fairness_{dim}_auc")

    max_disparity(report).to_csv(
        RESULTS_DIR / "nhanes_disparity_summary.csv", index=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-nhanes", action="store_true",
                        help="Run only the Pima stages")
    parser.add_argument("--quick", action="store_true",
                        help="Smaller search + bootstrap for faster debugging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    n_iter = 10 if args.quick else 30

    # Stage 1: Pima baseline
    pima_ctx = _stage_pima_baseline(n_search_iter=n_iter)

    # Stage 2: Pima resampling
    _stage_resampling(pima_ctx, "pima", list(PIMA.features))

    # Stage 3: NHANES (optional)
    if not args.skip_nhanes:
        try:
            _stage_nhanes_and_fairness(n_search_iter=n_iter)
        except FileNotFoundError as e:
            log.warning("Skipping NHANES stage: %s", e)
            log.warning("Place nhanes_diabetes.csv in data/raw/ to enable.")

    log.info("=" * 60)
    log.info("Done. See outputs/results/ and outputs/figures/.")
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
