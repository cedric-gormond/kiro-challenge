"""Constants for diabetes prediction pipeline."""

from typing import Final

# Feature groups for preprocessing
SKEWED_FEATURES: Final[list[str]] = [
    "glomerular_filtration_rate",
    "CRP",
    "cholesterol",
]

NORMAL_FEATURES: Final[list[str]] = [
    "alanine_aminotransferase",
    "aspartate_aminotransferase",
    "triglycerids",
    "hemoglobin",
    "leukocytes",
    "creatinine",
    "erythrocytes",
]

# Features to drop for linear models (high correlation)
LINEAR_MODEL_DROPPED_FEATURES: Final[list[str]] = [
    "creatinine",  # Keep GFR instead
    "aspartate_aminotransferase",  # Keep ALT instead
]

# Categorical features
CATEGORICAL_FEATURES: Final[list[str]] = [
    "sex",
    "hepatitis",
    "high_blood_pressure",
    "hyperlipidemia",
]

# Temporal features
TEMPORAL_FEATURES: Final[list[str]] = [
    "report_date_utc",
    "birth_date",
]

# Target features (dropped to prevent leakage)
TARGET_FEATURES: Final[list[str]] = [
    "hba1c",
    "fasting_blood_glucose",
]
