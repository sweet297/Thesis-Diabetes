# Data Card

This thesis uses two publicly available datasets. Neither is redistributed in this repository. Download instructions, schemas, and known limitations are below.

---

## Pima Indians Diabetes Dataset

### Provenance

- **Origin.** Collected by the US National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), 1988. Subjects are female Pima heritage, ≥21 years old, drawn from a single community near Phoenix, Arizona.
- **Public redistribution.** UCI Machine Learning Repository (original), Kaggle (most common).
- **License.** Public domain.
- **Size.** 768 rows × 9 columns (8 features + target).

### How to obtain

1. Kaggle: <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database>
2. Or directly from the UCI repository mirror.

Save the file as:

```
data/raw/diabetes_pima.csv
```

### Schema

| Column | Units | Plausible range | Notes |
|---|---|---|---|
| Pregnancies | count | 0–17 | 0 is valid |
| Glucose | mg/dL (2h oral GTT) | 40–200 | **0 encodes missing** |
| BloodPressure | mm Hg (diastolic) | 40–120 | **0 encodes missing** |
| SkinThickness | mm (triceps fold) | 5–100 | **0 encodes missing** |
| Insulin | μU/mL (2h serum) | 10–900 | **0 encodes missing** |
| BMI | kg/m² | 15–70 | **0 encodes missing** |
| DiabetesPedigreeFunction | dimensionless | 0.08–2.5 | family history score |
| Age | years | 21+ | participant age at enrolment |
| Outcome | {0, 1} | | 1 = diabetic within 5 years |

### Known limitations

- **Sex.** All female.
- **Ethnicity.** One group (Pima heritage).
- **Sample size.** 768 is small; test splits have ~150 samples, which drives wide bootstrap confidence intervals.
- **Missing data encoded as zero.** Handled by `data.py:_apply_zero_is_missing`, which converts clinically impossible zeros to `NaN` for the imputer to handle.
- **Age distribution.** Skewed younger than the general US adult population.

### Ethics

Widely redistributed and does not contain direct identifiers. The community it was drawn from has historically been over-studied without commensurate benefit returned to the community; this thesis uses the data as a *baseline benchmark* and explicitly questions whether models trained on it generalise — a pro-generalisation framing rather than a "Pima is representative" one.

---

## NHANES (National Health and Nutrition Examination Survey)

### Provenance

- **Origin.** US Centers for Disease Control and Prevention (CDC), National Center for Health Statistics. Continuous cross-sectional survey, ~5000 participants per 2-year cycle, nationally representative of the US civilian non-institutionalized population.
- **Public redistribution.** CDC website (raw SAS transport files), Kaggle (pre-cleaned subsets).
- **License.** Public domain (US government work).
- **Size as used here.** ~9000 rows after merging diabetes-relevant variables.

### How to obtain

Easiest path — pre-cleaned Kaggle version:

1. <https://www.kaggle.com/datasets/cdc/national-health-and-nutrition-examination-survey>
2. Or a pre-merged subset: <https://www.kaggle.com/datasets/mahendran1/nhanes-diabetes>

Raw path (more work, more control):

1. Visit <https://wwwn.cdc.gov/nchs/nhanes/>
2. Download Demographics, Examination, Laboratory, and Questionnaire modules for a recent cycle (e.g., 2017–2018 or 2015–2016).
3. Merge on `SEQN` (participant ID) using pandas.

Save the final file as:

```
data/raw/nhanes_diabetes.csv
```

The loader (`data.py:load_nhanes`) accepts either raw CDC column codes (`LBXGH`, `LBXGLU`, etc.) or a pre-cleaned file with readable column names.

### Schema (readable names used downstream)

| Column | CDC code | Units | Notes |
|---|---|---|---|
| glucose_fasting | LBXGLU | mg/dL | Lab-measured; only on subset with fasting blood draw |
| hba1c | LBXGH | % | Lab-measured; gold standard for diabetes diagnosis |
| bmi | BMXBMI | kg/m² | Measured, not self-reported |
| age | RIDAGEYR | years | Participant age |
| systolic_bp | BPXSY1 | mm Hg | First reading of the blood pressure sequence |
| total_cholesterol | LBXTC | mg/dL | Lab-measured |
| sex | RIAGENDR | {1=male, 2=female} | |
| ethnicity | RIDRETH1 | CDC 5-category | Mapped to readable labels in `fairness.py` |
| diabetes_raw | DIQ010 | {1=yes, 2=no, 3=borderline, 7=refused, 9=DK} | Self-report |
| **diabetes (target)** | *derived* | {0, 1} | Composite: self-report OR HbA1c≥6.5 OR fasting glucose≥126 |

### Target label construction

`data.py:_derive_nhanes_target` computes:

```
y = (self_report == 1) OR (hba1c >= 6.5) OR (fasting_glucose >= 126)
```

Rows where all three are missing are dropped (unlabellable). This follows American Diabetes Association diagnostic criteria and is more robust than self-report alone — about 20-30% of US diabetes cases are undiagnosed.

### Known limitations

- **Missing lab values.** HbA1c and fasting glucose are only measured on a subset of NHANES participants. Using the composite label drops some rows.
- **Cross-sectional.** No longitudinal follow-up; someone labelled "negative" may develop diabetes later.
- **Sampling weights not applied.** NHANES provides complex-sample weights for population-level estimates. We do not apply them — individual-level risk prediction uses unweighted estimates. This is noted as a scope limitation.
- **Type 1 vs Type 2 not separated.** Composite label is "any diabetes." ≥90% of adult cases are Type 2, so this is a minor concern for adult screening use cases.

### Ethics

- De-identified. All direct identifiers were removed by CDC before public release.
- No IRB review required for secondary analysis of fully public de-identified CDC data.
- We do not attempt re-identification, do not combine with any external data, and report only aggregate statistics.

---

## Cross-dataset shared schema

For the replication experiment in notebook 03, both datasets are projected onto a shared feature space via `data.to_shared_schema()`:

| Shared name | From Pima | From NHANES |
|---|---|---|
| glucose | Glucose (2h OGTT) | glucose_fasting |
| bmi | BMI | bmi |
| age | Age | age |
| blood_pressure | BloodPressure (diastolic) | systolic_bp |

**Caveat — this mapping is not clinically exact.** Pima's glucose is a 2-hour OGTT; NHANES uses fasting plasma glucose. Pima's blood pressure is diastolic; NHANES is systolic. These differences are themselves part of the population shift story — we quantify them in notebook 03 with KS tests. The thesis should be explicit that the replication experiment measures joint (population + measurement protocol) shift, not pure population shift.

---

## Reproducibility

The combination of `SEED = 42` in `config.py` and the pinned dependencies in `requirements.txt` constitutes the reproducibility contract. Anyone with the same CSV files and `pip install -e ".[dev]"` should produce the same figures and metric tables to within floating-point precision.

For integrity checks on your own downloads, the standard Unix tools work fine:

```bash
sha256sum data/raw/diabetes_pima.csv
sha256sum data/raw/nhanes_diabetes.csv
```

Record the outputs in your lab notebook the first time you run the pipeline.
