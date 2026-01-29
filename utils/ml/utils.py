"""Utility functions for data exploration and preprocessing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


@dataclass
class OutlierStats:
    """Outlier statistics for a feature."""

    feature: str
    n_samples: int
    data_errors: int
    extreme_values: int
    skewness: float
    max_z_score: float
    medical_violations: int
    min_val: float
    max_val: float


def classify_outliers(df: pd.DataFrame, feature: str, ref_range=None) -> OutlierStats:
    """Classify outliers into data errors, extreme values, and skewness."""
    series = df[feature].dropna()

    if len(series) == 0:
        return None

    # Z-scores for data errors
    z_scores = (
        np.abs((series - series.mean()) / series.std())
        if series.std() > 0
        else pd.Series([0] * len(series))
    )
    data_errors = (z_scores > 6).sum()

    # Extreme clinical values (1st/99th percentile)
    q1, q99 = series.quantile([0.01, 0.99])
    extreme = ((series < q1) | (series > q99)).sum()

    # Medical violations
    medical_violations = 0
    if ref_range:
        range_obj = ref_range.get_range()
        if range_obj.lower:
            medical_violations += (series < range_obj.lower * 0.5).sum()
        if range_obj.upper:
            medical_violations += (series > range_obj.upper * 2).sum()

    return OutlierStats(
        feature=feature,
        n_samples=len(series),
        data_errors=data_errors,
        extreme_values=extreme,
        skewness=series.skew(),
        max_z_score=z_scores.max(),
        medical_violations=medical_violations,
        min_val=series.min(),
        max_val=series.max(),
    )


def get_numerical_columns(df: pd.DataFrame, exclude: list[str] = None) -> list[str]:
    """Get names of numerical columns in a DataFrame."""
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if exclude:
        numerical_cols = [col for col in numerical_cols if col not in exclude]
    return numerical_cols


def get_categorical_columns(df: pd.DataFrame, exclude: list[str] = None) -> list[str]:
    """Get names of categorical columns in a DataFrame."""
    categorical_cols = df.select_dtypes(include=["category"]).columns.tolist()
    if exclude:
        categorical_cols = [col for col in categorical_cols if col not in exclude]
    return categorical_cols


def bootstrap_metric_ci(
    y_true, y_pred_proba, metric_fn, n_bootstraps=1000, ci=0.95, random_state=42
):
    rng = np.random.RandomState(random_state)
    scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = metric_fn(y_true[indices], y_pred_proba[indices])
        scores.append(score)

    scores = np.array(scores)
    lower = np.percentile(scores, (1 - ci) / 2 * 100)
    upper = np.percentile(scores, (1 + ci) / 2 * 100)

    return scores.mean(), lower, upper


def compute_pr_with_ci(y_true, y_pred_proba, n_bootstraps=1000):
    ap, lower, upper = bootstrap_metric_ci(
        y_true, y_pred_proba, average_precision_score, n_bootstraps=n_bootstraps
    )
    return ap, lower, upper
