"""Custom sklearn transformers for diabetes prediction preprocessing."""

from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler

from utils.ml.constants import (
    LINEAR_MODEL_DROPPED_FEATURES,
    NORMAL_FEATURES,
    SKEWED_FEATURES,
)


class FeatureDropper(BaseEstimator, TransformerMixin):
    """Drop specified features from DataFrame.

    Used to remove highly correlated features for linear models.
    """

    def __init__(self, features_to_drop: Optional[list[str]] = None):
        self.features_to_drop = features_to_drop or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Drop specified features."""
        features_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Drop features that exist in the dataframe
        cols_to_drop = [col for col in self.features_to_drop if col in features_df.columns]
        if cols_to_drop:
            features_df = features_df.drop(columns=cols_to_drop)

        return features_df


def create_preprocessing_pipeline(config: dict[str, Any], model_type: str = "tree") -> Pipeline:
    """Create statistical preprocessing pipeline."""
    preprocessing_config = config["preprocessing"]

    # Use constants for feature groups
    skewed_features = list(SKEWED_FEATURES)
    normal_features = list(NORMAL_FEATURES)

    # Filter out dropped features from scaling lists for linear models
    if model_type == "linear":
        skewed_features = [f for f in skewed_features if f not in LINEAR_MODEL_DROPPED_FEATURES]
        normal_features = [f for f in normal_features if f not in LINEAR_MODEL_DROPPED_FEATURES]

    scaling = ColumnTransformer(
        transformers=[
            ("power", PowerTransformer(method="yeo-johnson"), skewed_features),
            ("standard", RobustScaler(), normal_features),
        ],
        remainder="passthrough",
    )
    scaling.set_output(transform="pandas")

    # Build pipeline based on model type
    steps = [
        ("outlier", OutlierHandler()),
        (
            "impute",
            MedicalImputer(
                tier1_threshold=preprocessing_config["imputer_tier1"],
                tier2_threshold=preprocessing_config["imputer_tier2"],
            ),
        ),
        ("scale", scaling),
    ]

    # Add feature dropper for linear models
    if model_type == "linear":
        steps.insert(
            0,
            (
                "drop_correlated",
                FeatureDropper(features_to_drop=LINEAR_MODEL_DROPPED_FEATURES),
            ),
        )

    return Pipeline(steps)


class DateFilter(BaseEstimator, TransformerMixin):
    """Filter rows based on date column bounds."""

    def __init__(
        self,
        date_column: str = "report_date_utc",
        min_date: datetime = datetime(2000, 1, 1),
        max_date: datetime = datetime(2024, 12, 31),
    ):
        self.date_column = date_column
        self.min_date = min_date
        self.max_date = max_date

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Filter rows based on date bounds."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        if self.date_column in X_df.columns:
            dates = pd.to_datetime(X_df[self.date_column], errors="coerce")
            mask = dates.between(self.min_date, self.max_date)
            return X_df[mask]

        return X_df


class AgeCalculator(BaseEstimator, TransformerMixin):
    """Calculate age from birth_date and report_date_utc, with filtering."""

    def __init__(
        self,
        min_age: float = 18,
        max_age: float = 100,
        drop_birth_date: bool = True,
        birth_date_col: str = "birth_date",
        report_date_col: str = "report_date_utc",
    ):
        self.min_age = min_age
        self.max_age = max_age
        self.drop_birth_date = drop_birth_date
        self.birth_date_col = birth_date_col
        self.report_date_col = report_date_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Calculate age, filter, and optionally drop birth_date."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        if self.birth_date_col in X_df.columns and self.report_date_col in X_df.columns:
            birth = pd.to_datetime(X_df[self.birth_date_col], errors="coerce")
            report = pd.to_datetime(X_df[self.report_date_col], errors="coerce")
            X_df["age"] = (report - birth).dt.days / 365.25

            # Filter by age bounds
            X_df = X_df[X_df["age"].between(self.min_age, self.max_age)]

            # Drop birth_date if requested
            if self.drop_birth_date:
                X_df = X_df.drop(columns=[self.birth_date_col])

        return X_df


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical features using LabelEncoder."""

    def __init__(self, columns: Optional[list[str]] = None):
        self.columns = columns
        self.encoders_ = {}

    def fit(self, X, y=None):
        """Fit label encoders for each categorical column."""
        from sklearn.preprocessing import LabelEncoder

        data_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Auto-detect categorical columns if not specified
        if self.columns is None:
            self.columns = data_df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Fit encoder for each column
        for col in self.columns:
            if col in data_df.columns:
                label_encoder = LabelEncoder()
                valid_mask = data_df[col].notna()
                if valid_mask.any():
                    label_encoder.fit(data_df.loc[valid_mask, col])
                    self.encoders_[col] = label_encoder

        return self

    def transform(self, X):
        """Transform categorical columns to numeric labels."""
        data_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        for col, encoder in self.encoders_.items():
            if col in data_df.columns:
                valid_mask = data_df[col].notna()
                if valid_mask.any():
                    try:
                        data_df.loc[valid_mask, col] = encoder.transform(
                            data_df.loc[valid_mask, col]
                        )
                    except ValueError:
                        # Unknown category - set to -1
                        data_df.loc[valid_mask, col] = -1

        return data_df


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Handle outliers: remove extreme errors (Z>6), clip the rest at percentiles."""

    def __init__(
        self,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        columns: Optional[list[str]] = None,
        z_threshold: float = 6,
        clip_only: bool = True,
    ):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.columns = columns
        self.z_threshold = z_threshold
        self.clip_only = clip_only
        self.clip_values_ = {}
        self.mean_std_ = {}

    def fit(self, X, y=None):
        """Learn bounds from training data."""
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        cols = self.columns or X_df.select_dtypes(include=[np.number]).columns

        for col in cols:
            if col in X_df.columns:
                series = X_df[col].dropna()

                if len(series) > 0:
                    # Learn percentile bounds
                    lower = series.quantile(self.lower_quantile)
                    upper = series.quantile(self.upper_quantile)
                    self.clip_values_[col] = (lower, upper)

                    # Learn mean/std for Z-scores
                    if series.std() > 0:
                        self.mean_std_[col] = (series.mean(), series.std())

        return self

    def transform(self, X):
        """Apply outlier clipping (no row removal in transform)."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Only clip at percentiles (never remove rows in transform)
        for col, (lower, upper) in self.clip_values_.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].clip(lower=lower, upper=upper)

        return X_df

    def fit_transform(self, X, y=None):
        """Fit and transform - can remove extreme outliers during training."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # First fit to learn bounds
        self.fit(X_df, y)

        if not self.clip_only:
            # Remove extreme data errors (Z > threshold) - ONLY during fit_transform
            for col, (mean_val, std_val) in self.mean_std_.items():
                if col in X_df.columns:
                    z_scores = ((X_df[col] - mean_val) / std_val).abs()
                    mask = (z_scores <= self.z_threshold) | X_df[col].isna()
                    X_df = X_df[mask]

        # Then clip remaining outliers
        for col, (lower, upper) in self.clip_values_.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].clip(lower=lower, upper=upper)

        return X_df


class MedicalImputer(BaseEstimator, TransformerMixin):
    """Handle missing data with tier-based strategy for medical data.

    STATISTICAL - must fit on training data only.
    """

    def __init__(
        self,
        tier1_threshold: float = 30,
        tier2_threshold: float = 60,
    ):
        self.tier1_threshold = tier1_threshold
        self.tier2_threshold = tier2_threshold
        self.missing_pcts_ = {}
        self.imputers_ = {}
        self.tier1_cols_ = []
        self.tier2_cols_ = []
        self.tier3_cols_ = []
        self.feature_names_in_ = None
        self.feature_names_out_ = None

    def fit(self, X, y=None):
        """Categorize features by missing % and fit imputers."""
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = X_df.columns.tolist()

        # Calculate missing percentages for numeric columns only
        numeric_cols = X_df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            missing_pct = X_df[col].isna().sum() / len(X_df) * 100
            self.missing_pcts_[col] = missing_pct

            if missing_pct < self.tier1_threshold:
                self.tier1_cols_.append(col)
            elif missing_pct < self.tier2_threshold:
                self.tier2_cols_.append(col)
            else:
                self.tier3_cols_.append(col)

        # Fit imputers
        if self.tier1_cols_:
            self.imputers_["tier1"] = SimpleImputer(strategy="median")
            self.imputers_["tier1"].fit(X_df[self.tier1_cols_])

        if self.tier2_cols_:
            self.imputers_["tier2"] = SimpleImputer(strategy="median")
            self.imputers_["tier2"].fit(X_df[self.tier2_cols_])

        if self.tier3_cols_:
            self.imputers_["tier3"] = SimpleImputer(strategy="median")
            self.imputers_["tier3"].fit(X_df[self.tier3_cols_])

        return self

    def transform(self, X):
        """Apply tier-based imputation strategy."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Tier 1: Simple median imputation
        if self.tier1_cols_:
            X_df[self.tier1_cols_] = self.imputers_["tier1"].transform(X_df[self.tier1_cols_])

        # Tier 2: Median imputation + presence indicator
        for col in self.tier2_cols_:
            X_df[f"{col}_presence"] = X_df[col].notna().astype(int)
        if self.tier2_cols_:
            X_df[self.tier2_cols_] = self.imputers_["tier2"].transform(X_df[self.tier2_cols_])

        # Tier 3: Presence indicator + median imputation
        for col in self.tier3_cols_:
            X_df[f"{col}_presence"] = X_df[col].notna().astype(int)
        if self.tier3_cols_:
            X_df[self.tier3_cols_] = self.imputers_["tier3"].transform(X_df[self.tier3_cols_])

        self.feature_names_out_ = X_df.columns.tolist()
        return X_df

    def get_feature_names_out(self, input_features=None):
        """Get names of selected features."""
        return self.feature_names_out_
