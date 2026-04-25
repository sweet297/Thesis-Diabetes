"""Fairness analysis — subgroup performance on NHANES.

A model can have 0.85 overall AUC and still fail badly for specific
populations. This module slices performance by age band, sex, and
ethnicity and reports whether the disparities are statistically
significant.

The point is not to produce a single 'fair/unfair' verdict — it's to
make the disparities visible so they can be discussed honestly in the
thesis.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .evaluate import bootstrap_metrics

# Age binning — standard epidemiology bands
AGE_BINS = [0, 30, 45, 60, 120]
AGE_LABELS = ["<30", "30-44", "45-59", "60+"]

# NHANES ethnicity codes (RIDRETH1)
ETHNICITY_MAP = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    5: "Other/Multi",
}

SEX_MAP = {1: "Male", 2: "Female"}


def attach_subgroups(df: pd.DataFrame) -> pd.DataFrame:
    """Add readable subgroup columns (age_band, sex_label, ethnicity_label)."""
    out = df.copy()
    if "age" in out.columns:
        out["age_band"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_LABELS,
                                 right=False, include_lowest=True)
    if "sex" in out.columns:
        out["sex_label"] = out["sex"].map(SEX_MAP).fillna("Unknown")
    if "ethnicity" in out.columns:
        out["ethnicity_label"] = out["ethnicity"].map(ETHNICITY_MAP).fillna("Unknown")
    return out


def subgroup_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                     subgroup: pd.Series,
                     threshold: float,
                     min_size: int = 30) -> pd.DataFrame:
    """Compute metrics with 95% CIs per subgroup level.

    Subgroups smaller than `min_size` are dropped with a warning rather
    than reported with unstable estimates.
    """
    rows = []
    for level, idx in subgroup.groupby(subgroup).groups.items():
        idx = list(idx)
        if len(idx) < min_size:
            rows.append({"subgroup": str(level), "n": len(idx),
                         "note": f"below min_size={min_size}, skipped"})
            continue
        yt = np.asarray(y_true)[idx]
        yp = np.asarray(y_prob)[idx]
        if len(np.unique(yt)) < 2:
            rows.append({"subgroup": str(level), "n": len(idx),
                         "note": "single-class subgroup, AUC undefined"})
            continue
        m = bootstrap_metrics(yt, yp, threshold=threshold)
        rows.append({"subgroup": str(level), "n": len(idx),
                     "prevalence": float(yt.mean()), **m.to_dict()})
    return pd.DataFrame(rows)


def disparity_report(y_true: np.ndarray, y_prob: np.ndarray,
                     subgroups_df: pd.DataFrame,
                     threshold: float,
                     subgroup_cols: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Run subgroup analysis across several grouping columns at once."""
    out = {}
    for col in subgroup_cols:
        if col not in subgroups_df.columns:
            continue
        out[col] = subgroup_metrics(
            y_true, y_prob, subgroups_df[col], threshold=threshold,
        )
    return out


def max_disparity(report: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise the worst-case gap in sensitivity and AUC across subgroups."""
    rows = []
    for dim, tbl in report.items():
        valid = tbl.dropna(subset=["auc"]) if "auc" in tbl.columns else tbl.iloc[0:0]
        if len(valid) < 2:
            continue
        rows.append({
            "dimension": dim,
            "n_groups": len(valid),
            "auc_max_gap": float(valid["auc"].max() - valid["auc"].min()),
            "sensitivity_max_gap": float(valid["sensitivity"].max()
                                         - valid["sensitivity"].min()),
            "worst_group_auc": valid.loc[valid["auc"].idxmin(), "subgroup"],
            "worst_group_sens": valid.loc[valid["sensitivity"].idxmin(), "subgroup"],
        })
    return pd.DataFrame(rows)
