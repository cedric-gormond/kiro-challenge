"""Data pipeline utilities for diabetes prediction."""

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from utils.ml.constants import CATEGORICAL_FEATURES, TEMPORAL_FEATURES
from utils.ml.diabetes_target import create_diabetes_target
from utils.ml.preprocessing import (
    AgeCalculator,
    CategoricalEncoder,
    DateFilter,
)

PredictionMode = Literal["screening", "confirmation"]


@dataclass
class SplitData:
    """Container for train/test split data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    X_unlabeled_train: pd.DataFrame
    groups_unlabeled_train: pd.Series
    feature_names: list[str]


def load_data(db_path: Path) -> pd.DataFrame:
    """Load and join patient data from SQLite database."""
    sql_conn = sqlite3.connect(db_path)

    query = """
    SELECT 
        p.patient_id,
        p.birth_date,
        p.sex,
        p.hepatitis,
        p.high_blood_pressure,
        p.hyperlipidemia,
        l.report_date_utc,
        l.glomerular_filtration_rate,
        l.alanine_aminotransferase,
        l.aspartate_aminotransferase,
        l.CRP,
        l.cholesterol,
        l.creatinine,
        l.triglycerids,
        l.erythrocytes,
        l.leukocytes,
        l.hba1c,
        l.fasting_blood_glucose,
        l.hemoglobin
    FROM patient_info AS p
    INNER JOIN lab_test_results AS l ON p.patient_id = l.patient_id
    """

    df = pd.read_sql_query(query, sql_conn)
    sql_conn.close()

    # Cast some columns
    df[TEMPORAL_FEATURES] = df[TEMPORAL_FEATURES].apply(
        lambda x: pd.to_datetime(x, errors="coerce")
    )
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype("category")

    logging.info(f"Loaded data: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def data_cleaning(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Deterministic preprocessing and data cleaning."""
    df_temp = df.copy()

    # Step 1: Create diabetes target
    df_temp["diabetes"] = create_diabetes_target(
        df_temp, target_columns=["hba1c", "fasting_blood_glucose"]
    )
    logging.info(f"After target creation: {df_temp.shape[0]:,} rows")

    # Step 2: CRITICAL - Drop leakage features IMMEDIATELY
    df_temp = df_temp.drop(columns=["hba1c", "fasting_blood_glucose"])
    logging.info("Dropped HbA1c and fasting glucose (prevent target leakage)")

    # Step 3: Date filtering
    date_cfg = config["data"]
    date_filter = DateFilter(
        date_column="report_date_utc",
        min_date=pd.to_datetime(date_cfg["min_date"]),
        max_date=pd.to_datetime(date_cfg["max_date"]),
    )
    df_temp = date_filter.fit_transform(df_temp)
    logging.info(f"After date filter: {df_temp.shape[0]:,} rows")

    # Step 4: Age calculation
    age_cfg = config["data"]
    age_calc = AgeCalculator(
        min_age=age_cfg["min_age"],
        max_age=age_cfg["max_age"],
        drop_birth_date=age_cfg.get("drop_birth_date", True),
        birth_date_col="birth_date",
        report_date_col="report_date_utc",
    )
    df_temp = age_calc.fit_transform(df_temp)
    logging.info(f"After age calculation: {df_temp.shape[0]:,} rows")

    # Step 5: Categorical encoding (deterministic)
    cat_encoder = CategoricalEncoder(
        columns=["sex", "hepatitis", "high_blood_pressure", "hyperlipidemia"]
    )
    df_temp = cat_encoder.fit_transform(df_temp)
    logging.info(f"After categorical encoding: {df_temp.shape[0]:,} rows")

    return df_temp


def split_pre_post_diagnosis(
    df: pd.DataFrame, prediction_mode: PredictionMode = "screening"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into pre-diagnosis and post-diagnosis visits."""

    df_sorted = df.sort_values(["patient_id", "report_date_utc"])

    # Find first diagnosis date per patient
    first_positive_diagnosis = (
        df_sorted[df_sorted["diabetes"] == 1]
        .groupby("patient_id")["report_date_utc"]
        .min()
        .rename("first_positive_diagnosis_date")
    )
    logging.info(f"Patients with eventual diagnosis: {len(first_positive_diagnosis):,}")

    # Merge diagnosis dates
    df_temporal = df_sorted.merge(first_positive_diagnosis, on="patient_id", how="left")

    # Split pre/post diagnosis visits based on mode
    match prediction_mode:
        case "screening":
            # Exclude first diagnosis visit (predict FUTURE diabetes)
            df_non_diabetic_or_pre_diagnosis = df_temporal[
                df_temporal["first_positive_diagnosis_date"].isna()
                | (df_temporal["report_date_utc"] < df_temporal["first_positive_diagnosis_date"])
            ].copy()
            logging.info("Mode: PROGNOSTIC - Predicting future diabetes development")

        case "confirmation":
            # Include first diagnosis visit (predict CURRENT diabetes)
            df_non_diabetic_or_pre_diagnosis = df_temporal[
                df_temporal["first_positive_diagnosis_date"].isna()
                | (df_temporal["report_date_utc"] <= df_temporal["first_positive_diagnosis_date"])
            ].copy()
            logging.info("Mode: DIAGNOSTIC - Predicting current diabetes status")

        case _:
            raise ValueError(
                f"Invalid prediction_mode: {prediction_mode}. Must be 'screening' or 'confirmation'."
            )

    # Post-diagnosis visits: diagnosed AND on/after diagnosis date (same for both modes)
    df_diabetic_post_diagnosis = df_temporal[
        df_temporal["first_positive_diagnosis_date"].notna()
        & (df_temporal["report_date_utc"] >= df_temporal["first_positive_diagnosis_date"])
    ].copy()

    # Create labels based on mode
    match prediction_mode:
        case "screening":
            # Label: Will patient be diagnosed in future? (patient-level)
            df_non_diabetic_or_pre_diagnosis["diabetes_outcome"] = (
                df_non_diabetic_or_pre_diagnosis["first_positive_diagnosis_date"].notna()
            ).astype(float)

        case "confirmation":
            # Label: Does patient have diabetes now? (visit-level)
            df_non_diabetic_or_pre_diagnosis["diabetes_outcome"] = (
                df_non_diabetic_or_pre_diagnosis["diabetes"].fillna(0)
            ).astype(float)

    # For visits with missing lab values (diabetes=NaN), keep label as NaN
    diabetes_is_nan = df_non_diabetic_or_pre_diagnosis["diabetes"].isna()
    df_non_diabetic_or_pre_diagnosis.loc[diabetes_is_nan, "diabetes_outcome"] = np.nan

    #  Handle same-day multiple visits
    # Strategy: Prioritize visits with diabetes=1, otherwise keep any one visit
    # Identify patient-date combinations with multiple visits
    visit_counts = df_non_diabetic_or_pre_diagnosis.groupby(
        ["patient_id", "report_date_utc"], as_index=False
    ).size()
    patient_date_with_multiple_visits = visit_counts[visit_counts["size"] > 1][
        ["patient_id", "report_date_utc"]
    ]

    logging.info(
        f"Patient-date combinations with multiple visits: {len(patient_date_with_multiple_visits):,}"
    )

    # Get rows with multiple visits
    df_multiple = df_non_diabetic_or_pre_diagnosis.merge(
        patient_date_with_multiple_visits, on=["patient_id", "report_date_utc"]
    )

    # Sort to prioritize diabetes=1, then take first row per patient-date
    df_selected = (
        df_multiple.assign(diabetes_sort=lambda x: x["diabetes"].fillna(-1))
        .sort_values(
            ["patient_id", "report_date_utc", "diabetes_sort"],
            ascending=[True, True, False],
        )
        .groupby(["patient_id", "report_date_utc"], as_index=False)
        .first()
        .drop(columns=["diabetes_sort"])
    )

    # Update diabetes_outcome based on the selected row
    df_selected["diabetes_outcome"] = (df_selected["first_positive_diagnosis_date"].notna()).astype(
        float
    )
    diabetes_is_nan = df_selected["diabetes"].isna()  # Keep NaN for visits with missing lab values
    df_selected.loc[diabetes_is_nan, "diabetes_outcome"] = np.nan

    logging.info(f"Selected {len(df_selected):,} representative visits")

    # Remove the original multiple rows
    df_single = (
        df_non_diabetic_or_pre_diagnosis.merge(
            patient_date_with_multiple_visits,
            on=["patient_id", "report_date_utc"],
            how="left",
            indicator=True,
        )
        .query('_merge == "left_only"')
        .drop(columns=["_merge"])
    )

    # Combine single visits + selected from multiple visits
    df_non_diabetic_or_pre_diagnosis = pd.concat([df_single, df_selected], ignore_index=True)
    logging.info(
        f"Final dataset: {len(df_non_diabetic_or_pre_diagnosis):,} unique patient-date visits"
    )

    # Drop the diagnosis date column (no longer needed)
    df_non_diabetic_or_pre_diagnosis = df_non_diabetic_or_pre_diagnosis.drop(
        columns=["first_positive_diagnosis_date"]
    )
    df_diabetic_post_diagnosis = df_diabetic_post_diagnosis.drop(
        columns=["first_positive_diagnosis_date"]
    )

    return df_non_diabetic_or_pre_diagnosis, df_diabetic_post_diagnosis


def prepare_train_test_split(
    df_non_diabetic_or_pre_diagnosis: pd.DataFrame, config: dict[str, Any]
) -> SplitData:
    """Prepare train/test split with proper handling of labeled/unlabeled data.

    Returns:
        SplitData object containing all split data
    """
    # Prepare data for modeling
    df_modeling = df_non_diabetic_or_pre_diagnosis.drop(
        columns=["diabetes", "report_date_utc"], errors="ignore"
    ).rename(columns={"diabetes_outcome": "diabetes"})

    y = df_modeling["diabetes"]
    X = df_modeling.drop(columns=["diabetes", "patient_id"])
    groups = df_modeling["patient_id"]

    # Filter to labeled data only
    labeled_mask = y.notna()
    X_labeled = X[labeled_mask]
    y_labeled = y[labeled_mask]
    groups_labeled = groups[labeled_mask]

    # Extract unlabeled data for semi-supervised learning
    X_unlabeled = X[~labeled_mask]
    groups_unlabeled = groups[~labeled_mask]

    # NOTE: Prevent patient overlap between labeled and unlabeled data
    patients_with_labels = set(groups_labeled.unique())
    patients_fully_unlabeled = set(groups_unlabeled.unique()) - patients_with_labels

    # Filter unlabeled data to only include fully unlabeled patients
    unlabeled_patient_mask = groups_unlabeled.isin(patients_fully_unlabeled)
    X_unlabeled = X_unlabeled[unlabeled_patient_mask]
    groups_unlabeled = groups_unlabeled[unlabeled_patient_mask]

    logging.info(f"Labeled samples: {len(X_labeled):,} from {len(patients_with_labels):,} patients")
    logging.info(
        f"Unlabeled samples: {len(X_unlabeled):,} from {len(patients_fully_unlabeled):,} fully unlabeled patients"
    )
    logging.info(
        f"Unlabeled ratio: {len(X_unlabeled) / (len(X_labeled) + len(X_unlabeled)):.1%} of total"
    )

    # Single train/test split
    sgkf = StratifiedGroupKFold(
        n_splits=config["split"]["n_splits"],
        shuffle=config["split"]["shuffle"],
        random_state=config["general"]["random_state"],
    )
    train_idx, test_idx = next(sgkf.split(X_labeled, y_labeled, groups_labeled))

    X_train, X_test = X_labeled.iloc[train_idx], X_labeled.iloc[test_idx]
    y_train, y_test = y_labeled.iloc[train_idx], y_labeled.iloc[test_idx]
    groups_train = groups_labeled.iloc[train_idx]

    # Filter unlabeled data to prevent leakage: exclude test patients
    test_patients = set(groups_labeled.iloc[test_idx])
    unlabeled_train_mask = ~groups_unlabeled.isin(test_patients)
    X_unlabeled_train = X_unlabeled[unlabeled_train_mask]
    groups_unlabeled_train = groups_unlabeled[unlabeled_train_mask]

    feature_names = X_train.columns.tolist()

    logging.info(f"Train: {len(X_train):,} samples ({y_train.mean():.1%} positive)")
    logging.info(f"Test:  {len(X_test):,} samples ({y_test.mean():.1%} positive)")
    logging.info(f"Unlabeled (train only): {len(X_unlabeled_train):,} samples")

    return SplitData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        X_unlabeled_train=X_unlabeled_train,
        groups_unlabeled_train=groups_unlabeled_train,
        feature_names=feature_names,
    )
