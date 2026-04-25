# Thesis Outline

This document maps the code in this repository to the structure of your written thesis. Think of it as a bridge between "what experiments you ran" and "what chapters you'll write."

## Chapter 1 — Introduction

**What to write.** Motivate why diabetes prediction matters (prevalence, cost, screening context), why ML pipelines for it need scrutiny, and what your contribution is.

**Your research question — one sentence:**
> *The SMOTE + XGBoost + SHAP pipeline is a common default in diabetes prediction. Does SMOTE actually help XGBoost, and does it change what SHAP says the most important features are?*

**Code to cite:** none in this chapter — it's framing.

## Chapter 2 — Background and Related Work

**What to write.** Short literature review covering:
- Diabetes epidemiology (1-2 paragraphs)
- Class imbalance in medical ML and common handling methods (SMOTE, undersampling, class weighting)
- Gradient boosting / XGBoost in medical applications
- SHAP and interpretability requirements for clinical ML
- **The research gap:** Most papers using SMOTE+XGBoost+SHAP don't question whether each component is necessary. You'll test this.

**Code to cite:** none — this is a literature chapter.

## Chapter 3 — Data

**What to write.** Dataset descriptions, preprocessing decisions, and ethics.

- Pima Indians Diabetes: origin (NIDDK 1988), size (768), population limitations, the zeros-as-missing issue
- NHANES: origin (CDC), size (~9000), composite ADA diabetes label, population representativeness
- Why the zeros-as-missing fix matters, with a before/after missingness table
- Train/validation/test split strategy

**Code to cite:** `src/thesis_diabetes/data.py`, `docs/data_card.md`.

## Chapter 4 — Methodology

**What to write.** The defensible rationale for every methodological choice.

Pull the relevant sections directly from `docs/methodology.md`:
- The `imblearn.Pipeline` no-leakage design
- Median imputation over mean / MICE
- Four-condition resampling experiment design (this is the centrepiece)
- Isotonic calibration over Platt scaling
- Bootstrap 95% confidence intervals on metrics
- Youden's J threshold selection
- SHAP for explanation; Jaccard + Spearman for comparing rankings
- Fairness subgroup analysis

**Code to cite:** `src/thesis_diabetes/preprocess.py`, `models.py`, `evaluate.py`, `resampling.py`, `explain.py`, `fairness.py`.

## Chapter 5 — Experiments and Results

This is where the actual findings go. Structure it to match the three notebooks:

### 5.1 Pima Baseline (notebook 01)

- Table: AUC / Brier / sensitivity / specificity with 95% CIs for LogReg, RandomForest, XGBoost, XGBoost+Cal
- Figure: ROC curves (`pima_roc.png`)
- Figure: Precision-recall curves (`pima_pr.png`)
- Figure: Calibration before vs. after isotonic (`pima_calibration.png`)
- Figure: AUC forest plot (`pima_auc_forest.png`)
- Finding: Does XGBoost beat the baselines clearly, or are their CIs overlapping?

### 5.2 The Resampling Experiment on Pima (notebook 02) — **THE CENTRAL RESULT**

- Table: four-condition performance table (`pima_resampling_performance.csv`)
- Figure: AUC forest plot across conditions (`pima_resampling_auc_forest.png`)
- Figure: Calibration across conditions (`pima_resampling_calibration.png`)
- Table: side-by-side SHAP rankings (`pima_resampling_shap_ranks.csv`)
- Four figures: one SHAP importance plot per condition
- Figures: Jaccard top-5 and Spearman agreement heatmaps
- Finding: Does SMOTE improve AUC beyond CI overlap? Does it preserve calibration? Do the SHAP top-5 lists agree across conditions?

### 5.3 Replication on NHANES (notebook 03)

- Same tables and figures as 5.2 but on NHANES
- A direct Pima vs. NHANES comparison table (`cross_dataset_resampling_comparison.csv`)
- Finding: Does the Pima finding hold on NHANES?

### 5.4 Fairness Analysis (notebook 03, section 5)

- Subgroup metrics per dimension (age band, sex, ethnicity) with 95% CIs
- Worst-case disparity summary
- Forest plots per dimension (sensitivity and AUC)
- Finding: Does the best-performing model work equally well across demographic subgroups?

## Chapter 6 — Discussion

**What to write.** Interpret what you found. This is where the thesis earns its grade.

Three things to address:

1. **Answer the research question directly.** One sentence, grounded in numbers: *"We find that SMOTE [does / does not] improve XGBoost's AUC significantly on Pima (overlap of 95% CIs: [low, high] vs [low, high]), and [does / does not] agree with alternatives on SHAP top-5 (Jaccard = X across conditions)."*

2. **Relate to the literature.** Does your finding align with or challenge prior work? If SMOTE is universally used in the literature and you find it's unnecessary, that's worth saying clearly.

3. **Implications for practice.** What should someone doing a diabetes-prediction project do — use SMOTE? Skip it? Use `scale_pos_weight` instead?

## Chapter 7 — Limitations and Future Work

Be honest about scope. Pull from `docs/methodology.md` section 13:

- Sample size (Pima is small; confidence intervals are wide)
- No separation of Type 1 vs. Type 2
- Cross-sectional, not longitudinal
- Unweighted NHANES (doesn't use CDC survey weights)
- No deployment; offline evaluation only

## Chapter 8 — Conclusion

One page. Summarise contributions, restate the finding, and point to the most important piece of future work.

---

## Appendices

- **Appendix A — Full methodology.** Copy `docs/methodology.md` verbatim.
- **Appendix B — Data card.** Copy `docs/data_card.md` verbatim. Includes download instructions and file fingerprints.
- **Appendix C — Reproducibility.** How to run everything: `pip install -e ".[dev]"`, place data files, `make reproduce`.
- **Appendix D — Full SHAP tables.** The complete feature importance CSVs from `outputs/results/`.

---

## Timeline suggestion (typical undergrad pacing)

Assuming ~8 weeks from "everything runs" to "thesis submitted":

| Week | What to do |
|---|---|
| 1 | Run all three notebooks end-to-end. Fill in the "Takeaways" sections. Identify which of Finding A/B/C holds. |
| 2 | Write Chapters 1 and 2 (intro + literature review). |
| 3 | Write Chapter 3 (data). |
| 4 | Write Chapter 4 (methodology). |
| 5–6 | Write Chapter 5 (results). This is the longest chapter. |
| 7 | Write Chapters 6, 7, 8 (discussion, limitations, conclusion). |
| 8 | Revise, format, proofread, assemble appendices. |

Some weeks you'll run more experiments when the writing reveals gaps. That's normal.

---

## Viva / defense prep

When your committee asks questions, the answers are in `docs/methodology.md`. Before your defense:

1. Read methodology.md start to finish. For each section, practice explaining it in 1-2 sentences in your own words.
2. Be ready to explain: why SMOTE can leak, why we use `imblearn.Pipeline`, why bootstrap CIs, why Youden, why isotonic calibration, why Jaccard + Spearman for SHAP comparison.
3. If asked "why didn't you use [X]?" — point to the defensible alternative you did choose, not to the tool's defaults.

If a committee member asks about something in the code you can't explain, tell them honestly: "I'd need to check that section and come back to you." Better than guessing.
