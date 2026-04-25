"""Central configuration.

Every path, seed, and dataset schema lives here — one source of truth,
so notebooks and scripts can be short and the whole pipeline is
reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# -- Paths ------------------------------------------------------------------

# Project root is two parents up from this file: src/thesis_diabetes/config.py
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR: Path = PROJECT_ROOT / "outputs" / "results"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# -- Reproducibility --------------------------------------------------------

# Single seed used everywhere a random number is drawn: train/test split,
# SMOTE, RandomizedSearchCV, bootstrap resampling.
SEED: int = 42

# Bootstrap resamples for 95% confidence intervals on AUC.
# 1000 is the standard choice — large enough for stable percentiles,
# fast enough to run in seconds.
N_BOOTSTRAP: int = 1000

# Cross-validation folds used during hyperparameter search.
N_CV_FOLDS: int = 5

# Number of random hyperparameter combinations to try for XGBoost.
# 30 is a reasonable compromise between thoroughness and runtime.
N_SEARCH_ITER: int = 30


# -- Dataset schemas --------------------------------------------------------

@dataclass(frozen=True)
class DatasetSchema:
    """Declares what a dataset looks like so loaders can validate it."""
    name: str
    target: str
    features: tuple[str, ...]
    # Columns where 0 is not a clinically valid value and should be
    # treated as missing. This is the Pima-specific fix that most
    # intro-ML tutorials skip.
    zero_is_missing: tuple[str, ...] = ()


PIMA = DatasetSchema(
    name="pima",
    target="Outcome",
    features=(
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ),
    zero_is_missing=(
        "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
    ),
)

NHANES = DatasetSchema(
    name="nhanes",
    target="diabetes",
    features=(
        "glucose_fasting", "hba1c", "bmi", "age",
        "systolic_bp", "total_cholesterol",
    ),
)


# -- Cross-dataset feature mapping -----------------------------------------

# Features present in both Pima and NHANES, renamed to a common
# canonical form so "train on one, test on the other" works.
SHARED_FEATURES: tuple[str, ...] = ("glucose", "bmi", "age", "blood_pressure")

PIMA_TO_SHARED: dict[str, str] = {
    "Glucose": "glucose",
    "BMI": "bmi",
    "Age": "age",
    "BloodPressure": "blood_pressure",
}

NHANES_TO_SHARED: dict[str, str] = {
    "glucose_fasting": "glucose",
    "bmi": "bmi",
    "age": "age",
    "systolic_bp": "blood_pressure",
}


# -- Training settings -----------------------------------------------------

@dataclass
class TrainConfig:
    """Training settings with sensible defaults."""
    test_size: float = 0.2
    val_size: float = 0.15       # calibration set carved out of train
    use_smote: bool = True


DEFAULT_TRAIN = TrainConfig()
