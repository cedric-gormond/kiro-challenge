"""Diabetes target variable creation using ADA diagnostic criteria."""

import numpy as np
import pandas as pd
from scipy import stats

from utils.ml.medical_reference import (
    FASTING_GLUCOSE_DIABETES_RANGE,
    HBA1C_DIABETES_RANGE,
    ReferenceRange,
)


def create_diabetes_target(
    df: pd.DataFrame,
    target_columns: list[str] = None,
    hba1c_range: ReferenceRange = HBA1C_DIABETES_RANGE,
    glucose_range: ReferenceRange = FASTING_GLUCOSE_DIABETES_RANGE,
) -> pd.Series:
    """Create diabetes target using ADA combined diagnostic criteria."""
    if target_columns is None:
        raise ValueError("target_columns is required")

    hba1c_col, glucose_col = target_columns
    hba1c = df[hba1c_col]
    fasting_glucose = df[glucose_col]

    hba1c_threshold = hba1c_range.get_range().upper
    glucose_threshold = glucose_range.get_range().upper

    hba1c_positive = hba1c >= hba1c_threshold
    glucose_positive = fasting_glucose >= glucose_threshold

    # Pandas int dont hold nan -> cast to float
    diabetes = (hba1c_positive | glucose_positive).astype(float)

    # target should be NaN when both are missing
    both_missing = hba1c.isna() & fasting_glucose.isna()
    diabetes[both_missing] = np.nan

    return diabetes


def analyze_feature_significance(
    df_screening: pd.DataFrame,
    df_confirmation: pd.DataFrame,
    numeric_features: list[str],
) -> pd.DataFrame:
    """
    Calculate statistical significance of features for both models."""

    results = []

    for feature in numeric_features:
        # Screening model
        screen_data = df_screening[df_screening["diabetes_outcome"].notna()]
        screen_neg = screen_data[screen_data["diabetes_outcome"] == 0][feature].dropna()
        screen_pos = screen_data[screen_data["diabetes_outcome"] == 1][feature].dropna()

        if len(screen_neg) > 0 and len(screen_pos) > 0:
            _, p_screen = stats.mannwhitneyu(screen_neg, screen_pos, alternative="two-sided")
        else:
            p_screen = 1.0

        # Confirmation model
        confirm_data = df_confirmation[df_confirmation["diabetes_outcome"].notna()]
        confirm_neg = confirm_data[confirm_data["diabetes_outcome"] == 0][feature].dropna()
        confirm_pos = confirm_data[confirm_data["diabetes_outcome"] == 1][feature].dropna()

        if len(confirm_neg) > 0 and len(confirm_pos) > 0:
            _, p_confirm = stats.mannwhitneyu(confirm_neg, confirm_pos, alternative="two-sided")
        else:
            p_confirm = 1.0

        results.append(
            {
                "feature": feature,
                "p_screening": p_screen,
                "p_confirmation": p_confirm,
                "min_p": min(p_screen, p_confirm),
            }
        )

    return pd.DataFrame(results).sort_values("min_p")
