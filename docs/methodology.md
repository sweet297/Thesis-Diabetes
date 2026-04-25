# Methodology

This document is the defensible rationale for every non-trivial decision in the pipeline. If your supervisor or a committee member asks *"why this and not that?"*, the answer is here — **stated in terms you can explain in your own words at a viva**.

## 1. Why XGBoost

Gradient-boosted trees consistently top leaderboards on small-to-medium tabular medical data. XGBoost also exposes feature importance and is well-supported by SHAP, which matters for the explainability part of the thesis.

We report two baselines alongside XGBoost:

- **Logistic regression** — the linear model a clinician would write by hand.
- **Random forest** — non-linear, no boosting.

Showing all three lets the thesis defensibly claim that the boosting contributes something over simpler alternatives (or honestly report that it does not).

## 2. Why the Pima zeros-as-missing fix

The Pima dataset encodes "not recorded" as `0` in clinically impossible places: zero glucose, zero BMI, zero blood pressure, zero skin thickness, zero insulin. If you train on these zeros unmodified, the model learns spurious correlations between "subject had a zero here" and the outcome — because missingness is not random.

`data.py:_apply_zero_is_missing` replaces these with `NaN` immediately after loading. The raw CSV on disk is never modified.

**Columns fixed:** `Glucose, BloodPressure, SkinThickness, Insulin, BMI`.
**Columns not fixed:** `Pregnancies` (zero pregnancies is valid), `Age`, `DiabetesPedigreeFunction`, `Outcome`.

## 3. Why median imputation (not mean or MICE)

Three candidates:

- **Mean** — pulled by outliers; medical features like insulin are right-skewed.
- **Median** — robust to outliers; easy to explain as "the typical value for this feature." **This is our default.**
- **Iterative (MICE)** — predicts each missing value from the other features. More sophisticated, harder to defend in a viva without explaining Bayesian imputation.

For an undergraduate thesis, median is the right choice: correct for skewed medical data, easy to defend.

## 4. Why SMOTE is inside an `imblearn.Pipeline` (critical for no-leakage)

This is the single most important design decision in the pipeline. **Applying SMOTE, imputation, or scaling to the full dataset before splitting into train/test leaks information from test into training** — which silently inflates reported metrics.

Putting these steps inside an `imblearn.Pipeline` object is how we prevent this. When we call `pipeline.fit(X_train, y_train)`:

- The imputer learns medians from `X_train` only
- The scaler learns means and standard deviations from `X_train` only
- SMOTE synthesises minority samples from `X_train` only
- At test time, these fitted statistics are applied to `X_test` (and SMOTE is skipped entirely)

`tests/test_preprocess.py::test_no_leakage_scaler_fits_on_train_only` is the regression test that would catch any accidental leakage.

**Why imblearn.Pipeline and not sklearn's Pipeline?** sklearn's Pipeline doesn't support resampling steps. imblearn's does. Same interface otherwise.

## 5. Why the four-condition resampling experiment

This is the thesis's central experiment. Most published SMOTE+XGBoost+SHAP papers simply assume SMOTE is necessary. We test that assumption by comparing four conditions:

| Condition | Training data | Loss function |
|---|---|---|
| `none` | Original, imbalanced | Uniform |
| `smote` | Balanced via synthetic minority samples | Uniform |
| `scale_pos` | Original, imbalanced | Weighted — XGBoost's native `scale_pos_weight` |
| `undersample` | Balanced via dropping majority samples | Uniform |

The hyperparameters are the same across all four — only the resampling changes. This isolates the effect of resampling from the effect of tuning.

**What this experiment can conclude:**

- If AUC CIs overlap heavily across conditions → SMOTE is not necessary for discrimination.
- If `scale_pos` matches SMOTE → XGBoost's native method is sufficient, SMOTE adds no value.
- If Brier scores differ → resampling affects calibration, not just ranking.
- If SHAP rankings differ across conditions → the "most important feature" claim is sensitive to resampling choice, which matters for interpretability.

## 6. Why isotonic calibration

XGBoost produces probabilities that discriminate well (high AUC) but are often not calibrated — a predicted 0.8 may not correspond to 80% positives in the real world. For clinical use this matters: a clinician acting on predicted probabilities needs them to mean what they claim.

Two calibration options:

- **Platt scaling (sigmoid)** — assumes a specific parametric form; safer when n < 1000.
- **Isotonic regression** — non-parametric; needs ~1000+ samples to avoid overfitting.

We use isotonic on both Pima and NHANES. For Pima (768 rows) this is on the edge; we note this as a limitation. Results on Brier score before and after are reported.

## 7. Why bootstrap confidence intervals on every metric

A point estimate of AUC on a ~150-sample Pima test fold has roughly a ±0.06 95% CI — which can swallow the entire improvement of one model over another. Reporting a single number without a CI is misleading.

**Method.** Resample the test set with replacement 1000 times, recompute the metric on each resample, and take the 2.5th and 97.5th percentiles. Seed fixed. This is the standard percentile bootstrap.

**How we use CIs to compare models.** If two models' 95% AUC CIs don't overlap, the difference is likely real. If they overlap heavily, we can't conclude one is better. This is a simpler, equally defensible alternative to a paired DeLong test — and much easier to explain in a viva.

## 8. Why Youden's J for threshold selection (not 0.5)

The default 0.5 threshold is only optimal when the two classes are balanced and FN and FP costs are equal. Neither holds for diabetes screening.

Youden's J = sensitivity + specificity - 1. Pick the threshold that maximises this. It's the point on the ROC curve farthest from the chance diagonal — a well-known, easy-to-explain choice.

## 9. Why SHAP for explanation

SHAP (SHapley Additive exPlanations) decomposes each prediction into contributions from each feature, based on cooperative game theory. For tree models, it's exact and computationally efficient.

We use SHAP for two things:

- **Global.** Rank features by mean |SHAP value| across the test set.
- **Per-condition.** Compare these rankings across the four resampling conditions — this is where the thesis's novel contribution lives.

## 10. Why Jaccard + Spearman for comparing SHAP rankings

Two complementary measures:

- **Jaccard on top-5 features** — "do these two conditions agree on who's in the top-5?" Intuitive and robust to noise in lower-ranked features.
- **Spearman rank correlation on all features** — "do the two full rankings agree?" Sensitive to changes anywhere in the ranking, not just the top.

Reporting both gives a richer picture. If both are high, SHAP is robust to resampling choice. If Jaccard is high but Spearman is low, the top features agree but the rest of the ranking shifts.

## 11. Why replicate on NHANES

A finding on Pima alone (768 women, one ethnicity) is fragile. Replication on NHANES (~9000 people, general US adults, both sexes) tests whether the finding is specific to Pima's quirks or reflects something more general.

**NHANES composite diabetes label.** We build the target as:

> Positive if (self-reported diabetes) OR (HbA1c ≥ 6.5%) OR (fasting glucose ≥ 126 mg/dL)

These are the American Diabetes Association diagnostic criteria. Using self-report alone would miss the ~20-30% of US diabetes cases that are undiagnosed.

## 12. Why fairness subgroup analysis

Overall AUC can hide large subgroup disparities. A model that scores 0.85 AUC overall but 0.68 on a particular ethnicity is not a good model — it's a biased one. NHANES includes sex and ethnicity, which lets us slice.

We report AUC and sensitivity per subgroup with bootstrap 95% CIs. Subgroups with fewer than 30 samples are flagged and dropped rather than reported with unstable estimates.

**What we don't do.** We don't enforce fairness constraints (demographic parity, equalized odds) because those involve value-laden choices that belong with the deployer, not with the researcher. We surface the disparities and discuss them honestly.

## 13. What this thesis doesn't do (honest scope)

- **Type 1 vs Type 2 separation.** NHANES doesn't cleanly distinguish them; our label is "any diabetes."
- **Longitudinal progression.** Cross-sectional data only.
- **Deployment.** No web app, no API, no clinical integration — this is an evaluation of a modeling pipeline, not a deployed system.
- **Claims of clinical utility.** Favourable offline metrics are necessary but not sufficient for real-world benefit.

Each of these is a legitimate future-work direction.

---

## References

- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
- Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*.
