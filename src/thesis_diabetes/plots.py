"""Plot helpers with consistent styling and automatic saving.

Every figure used in the thesis is generated here. Centralising the
styling means the final document has visually consistent figures
without matplotlib boilerplate in every notebook.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import FIGURES_DIR

# Thesis-ready defaults
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, name: str, subdir: str | None = None) -> Path:
    out_dir = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    # Vector too, for inclusion in the thesis PDF
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)
    return path


# -- ROC / PR / calibration -------------------------------------------------

def roc_comparison(results: dict[str, tuple[np.ndarray, np.ndarray]],
                   title: str, name: str) -> Path:
    """Overlay ROC curves. Input: {label: (y_true, y_prob)}."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, (y_true, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        from sklearn.metrics import auc
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    return _save(fig, name)


def pr_comparison(results: dict[str, tuple[np.ndarray, np.ndarray]],
                  title: str, name: str) -> Path:
    """Precision-recall curves — more informative on imbalanced data."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, (y_true, y_prob) in results.items():
        p, r, _ = precision_recall_curve(y_true, y_prob)
        from sklearn.metrics import average_precision_score
        ax.plot(r, p, lw=2,
                label=f"{label} (AP={average_precision_score(y_true, y_prob):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", frameon=True)
    return _save(fig, name)


def calibration_plot(results: dict[str, tuple[np.ndarray, np.ndarray]],
                     title: str, name: str, n_bins: int = 10) -> Path:
    """Reliability diagram — a calibrated model follows the diagonal."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, (y_true, y_prob) in results.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins,
                                                strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", lw=2, label=label)
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5,
            label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=True)
    return _save(fig, name)


# -- AUC comparison with CI error bars -------------------------------------

def auc_forest_plot(results_df: pd.DataFrame, title: str, name: str) -> Path:
    """Forest plot of AUCs with 95% CI error bars — for comparing conditions.

    Input: dataframe with columns {model-or-condition, auc, auc_ci_low, auc_ci_high}.
    """
    id_col = "condition" if "condition" in results_df.columns else "model"
    fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(results_df))))
    df = results_df.sort_values("auc")
    y_pos = np.arange(len(df))
    low = df["auc_ci_low"].to_numpy()
    high = df["auc_ci_high"].to_numpy()
    point = df["auc"].to_numpy()
    ax.errorbar(point, y_pos, xerr=[point - low, high - point],
                fmt="o", color="steelblue", capsize=4, lw=2, markersize=7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df[id_col])
    ax.set_xlabel("AUC (95% CI)")
    ax.set_title(title)
    return _save(fig, name)


# -- SHAP importance bar chart --------------------------------------------

def shap_importance_plot(importance_df: pd.DataFrame, title: str, name: str) -> Path:
    """Horizontal bar chart: features ranked by mean |SHAP value|."""
    fig, ax = plt.subplots(figsize=(7, max(4, 0.4 * len(importance_df))))
    df = importance_df.sort_values("mean_abs_shap")
    ax.barh(df["feature"], df["mean_abs_shap"],
            color=sns.color_palette("viridis", len(df)))
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title)
    return _save(fig, name)


# -- SHAP agreement heatmap -----------------------------------------------

def shap_agreement_heatmap(matrix: pd.DataFrame, title: str, name: str,
                           annot_fmt: str = ".2f") -> Path:
    """Heatmap of pairwise agreement (Jaccard or Spearman) between conditions.

    Rows and columns are resampling conditions; cells are similarity.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix.astype(float), annot=True, fmt=annot_fmt,
                cmap="YlGnBu", vmin=0, vmax=1, square=True, ax=ax,
                cbar_kws={"label": "Agreement"})
    ax.set_title(title)
    return _save(fig, name)


# -- Subgroup fairness forest plot ----------------------------------------

def subgroup_forest_plot(df: pd.DataFrame, metric: str, title: str, name: str) -> Path:
    """Forest plot of a metric with 95% CIs across subgroups."""
    valid = df.dropna(subset=[metric]).copy()
    valid = valid.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(valid))))
    y_pos = np.arange(len(valid))
    low = valid[f"{metric}_ci_low"].to_numpy()
    high = valid[f"{metric}_ci_high"].to_numpy()
    point = valid[metric].to_numpy()
    ax.errorbar(point, y_pos, xerr=[point - low, high - point],
                fmt="o", color="steelblue", capsize=4, lw=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(valid["subgroup"])
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(title)
    ax.axvline(point.mean(), color="gray", lw=1, ls="--", alpha=0.5)
    return _save(fig, name)
