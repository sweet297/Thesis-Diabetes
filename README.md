# Thesis: Does SMOTE Actually Help XGBoost on Diabetes Prediction?

[![CI](https://github.com/sweet297/Thesis-Diabetes/actions/workflows/ci.yml/badge.svg)](https://github.com/sweet297/Thesis-Diabetes/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Student:** Aya Mahboub · **Supervisor:** Jie Chen

---

## Research question

The SMOTE + XGBoost + SHAP pipeline is a common default in diabetes-prediction literature. Most published work assumes each component is necessary. This thesis tests that assumption by asking two specific questions:

1. **Does SMOTE actually improve XGBoost?** XGBoost has native imbalance handling via `scale_pos_weight`. If that works equally well, SMOTE adds complexity without benefit.
2. **Does SMOTE change what SHAP says?** If the "most important feature" depends on the resampling choice, that's a problem for clinical interpretability.

The experiment fits the same tuned XGBoost under four resampling conditions (no resampling, SMOTE, `scale_pos_weight`, random undersampling) and compares them on performance (AUC with bootstrap 95% CIs), calibration (Brier score), and SHAP feature rankings (Jaccard top-5 and Spearman). The finding is then replicated on a second, larger, more diverse dataset (NHANES) to test robustness.

---

## Project structure

```
thesis-diabetes/
├── src/thesis_diabetes/      ← All code, importable as a package
│   ├── config.py             ← Paths, seeds, dataset schemas
│   ├── data.py               ← Loaders + schema validation + Pima zero-as-missing fix
│   ├── preprocess.py         ← Leakage-free imputation / scaling / SMOTE pipeline
│   ├── models.py             ← LogReg / RF / XGBoost + RandomizedSearchCV + calibration
│   ├── evaluate.py           ← Bootstrap CIs, Youden threshold, AUC comparison
│   ├── resampling.py         ← ★ THE central experiment — four-condition comparison
│   ├── explain.py            ← SHAP importance
│   ├── fairness.py           ← Subgroup metrics
│   ├── cross_dataset.py      ← Pima ↔ NHANES replication
│   └── plots.py              ← All figures
├── notebooks/
│   ├── 01_pima_baseline.ipynb                   ← Set up tuned XGBoost on Pima
│   ├── 02_resampling_comparison_pima.ipynb      ← ★ The headline experiment
│   └── 03_replication_nhanes_and_fairness.ipynb ← Replicate on NHANES + fairness
├── tests/                    ← Pytest suite (22 tests, ~40s runtime)
├── docs/
│   ├── methodology.md        ← Defensible rationale for every choice
│   ├── thesis_outline.md     ← Maps experiments to thesis chapters
│   └── data_card.md          ← Dataset provenance, schema, ethics
├── data/raw/                 ← Drop Pima and NHANES CSVs here (gitignored)
├── models/ outputs/          ← Fitted models and generated figures (gitignored)
├── pyproject.toml requirements.txt Makefile
└── .github/workflows/ci.yml  ← Lint + tests on every push
```

---

## Quickstart

```bash
git clone https://github.com/sweet297/Thesis-Diabetes
cd Thesis-Diabetes

# Install (editable package + dev tools)
pip install -e ".[dev]"

# Run tests — should say "22 passed"
make test

# Drop data files into data/raw/ (see docs/data_card.md for download links):
#   data/raw/diabetes_pima.csv
#   data/raw/nhanes_diabetes.csv

# Reproduce the full thesis end-to-end:
make reproduce
```

The `reproduce` target runs all three notebooks top-to-bottom. Total runtime on a laptop: 10–20 minutes.

---

## What each notebook produces

### Notebook 01 — Pima Baseline
- Tables: test-set metrics for LogReg / RandomForest / XGBoost / XGBoost+Cal with 95% CIs
- Figures: ROC, precision-recall, calibration-before-vs-after, AUC forest plot
- Artifact: best XGBoost hyperparameters saved to `outputs/results/pima_best_xgb_params.json` (used by notebook 02)

### Notebook 02 — Resampling Comparison on Pima ★
- Tables: four-condition performance, side-by-side SHAP rankings, Jaccard / Spearman agreement matrices
- Figures: AUC forest across conditions, calibration comparison, one SHAP importance plot per condition, agreement heatmaps
- **This notebook produces the thesis's central finding.**

### Notebook 03 — Replication on NHANES + Fairness
- Same analysis as notebook 02 but on NHANES
- Pima vs. NHANES comparison table
- Fairness: subgroup performance by age band, sex, and ethnicity (with 95% CIs and forest plots)

---

## Reproducibility

Everything downstream of the raw CSVs is deterministic:

- A single `SEED = 42` in `src/thesis_diabetes/config.py` feeds every stochastic step: train/test split, SMOTE, RandomizedSearchCV sampling, bootstrap resampling.
- The preprocessing pipeline is an `imblearn.Pipeline` object. When you call `.fit()`, only the training data is seen. There is a regression test (`tests/test_preprocess.py::test_no_leakage_scaler_fits_on_train_only`) that would catch any accidental leakage.
- Continuous integration runs all 22 tests on Python 3.10, 3.11, and 3.12 for every push.

---

## Using the package outside the notebooks

```python
from thesis_diabetes import (
    load_pima, run_resampling_experiment,
    performance_table, shap_agreement_matrix,
)
from sklearn.model_selection import train_test_split

df = load_pima()
X, y = df[list(df.columns[:-1])], df['Outcome']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)

results = run_resampling_experiment(X_tr, y_tr, X_te, y_te,
                                    feature_names=list(X.columns))
print(performance_table(results))
print(shap_agreement_matrix(results, top_k=5))
```

---

## For your thesis defense

Before your viva, read `docs/methodology.md` start to finish. For each section, practice explaining the decision in 1-2 sentences in your own words. The document is deliberately structured so that every methodological choice has a defensible answer to "why this and not that?"

Specifically be ready to explain:

- Why the Pima zeros-as-missing fix matters
- Why `imblearn.Pipeline` prevents leakage and regular sklearn.Pipeline wouldn't work
- Why bootstrap 95% CIs (vs. just reporting point estimates)
- Why Youden's J for threshold selection (vs. 0.5 default)
- Why isotonic calibration
- Why Jaccard + Spearman for comparing SHAP rankings

---

## License

MIT — see `LICENSE`.
