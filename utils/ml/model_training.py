"""Model training utilities for diabetes prediction pipeline."""

import logging
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.semi_supervised import SelfTrainingClassifier
from xgboost import XGBClassifier

from utils.ml.evaluation import get_scoring_metrics
from utils.ml.logging_utils import log_section, log_subsection
from utils.ml.preprocessing import create_preprocessing_pipeline


def train_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    cv: StratifiedGroupKFold,
) -> dict:
    """Train baseline models to establish performance lower bounds.

    Returns
    -------
    dict
        Dictionary of baseline cv_results with metrics for each baseline model.
    """
    scoring = get_scoring_metrics()
    baseline_results = {}

    log_section(logging.getLogger(), "Baseline Models")

    # Baseline 1: Most Frequent (always predicts majority class)
    logging.info("Training Baseline 1: Most Frequent Classifier")
    dummy_most_frequent = DummyClassifier(strategy="most_frequent", random_state=42)
    cv_most_frequent = cross_validate(
        dummy_most_frequent,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )

    baseline_results["Baseline_MostFrequent"] = {
        metric: cv_most_frequent[f"test_{metric}"]
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    }

    logging.info(
        f"Most Frequent"
        f"\tF1: {cv_most_frequent['test_f1'].mean():.4f}"
        f"\tRecall: {cv_most_frequent['test_recall'].mean():.4f}"
        f"\tROC-AUC: {cv_most_frequent['test_roc_auc'].mean():.4f}"
    )

    # Baseline 2: Stratified (random predictions matching class distribution)
    logging.info("Training Baseline 2: Stratified Classifier")
    dummy_stratified = DummyClassifier(strategy="stratified", random_state=42)
    cv_stratified = cross_validate(
        dummy_stratified,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )

    baseline_results["Baseline_Stratified"] = {
        metric: cv_stratified[f"test_{metric}"]
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    }

    logging.info(
        f"Stratified"
        f"\tF1: {cv_stratified['test_f1'].mean():.4f}"
        f"\tRecall: {cv_stratified['test_recall'].mean():.4f}"
        f"\tROC-AUC: {cv_stratified['test_roc_auc'].mean():.4f}"
    )

    log_subsection(logging.getLogger(), "Baseline Summary")
    logging.info("Most Frequent: Always predicts majority class (non-diabetic)")
    logging.info("\tExpected: High accuracy, 0% recall, ROC-AUC ~0.50")
    logging.info("Stratified: Random predictions matching class distribution")
    logging.info("\tExpected: ROC-AUC ~0.50 (random guessing)")

    return baseline_results


def create_model_pipeline(
    preprocessing_pipeline: Pipeline,
    model_name: str,
    scale_pos_weight: float,
    random_state: int,
    config: dict[str, Any],
    model_type: str = "tree",
) -> Pipeline:
    """Create full modeling pipeline with preprocessing + classifier.

    Parameters
    ----------
    preprocessing_pipeline : Pipeline
        Base preprocessing pipeline.
    model_name : str
        Name of the model.
    scale_pos_weight : float
        Class weight ratio for imbalanced data.
    random_state : int
        Random seed for reproducibility.
    config : dict[str, Any]
        Configuration dictionary containing default parameters.
    model_type : str, optional
        Model type ("linear" or "tree"), by default "tree".

    Returns
    -------
    Pipeline
        Complete pipeline with preprocessing and classifier.
    """
    default_params = config.get("default_params", {}).get(model_name, {})

    # Create the specific classifier based on model_name
    if model_name == "LogisticRegression":
        classifier = LogisticRegression(
            **default_params,
            random_state=random_state,
        )
    elif model_name == "XGBoost":
        classifier = XGBClassifier(
            **default_params,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        [
            ("preprocessing", preprocessing_pipeline),
            ("classifier", classifier),
        ]
    )


def get_param_grid(model_name: str, config: dict[str, Any]) -> dict:
    """Get hyperparameter grid for model from config.

    Parameters
    ----------
    model_name : str
        Name of the model.
    config : dict[str, Any]
        Configuration dictionary containing hyperparameters.

    Returns
    -------
    dict
        Hyperparameter grid for GridSearchCV.
    """
    return config.get("hyperparameters", {}).get(model_name, {})


def train_semi_supervised_single_fold(
    X_train_fold: pd.DataFrame,
    y_train_fold: pd.Series,
    X_unlabeled_fold: pd.DataFrame,
    X_val_fold: pd.DataFrame,
    y_val_fold: pd.Series,
    preprocessing_pipeline: Pipeline,
    model_factory: Callable,
) -> dict[str, float]:
    """Train and evaluate semi-supervised model on a single CV fold."""
    # Fit preprocessing on labeled training fold only
    prep_fitted = preprocessing_pipeline.fit(X_train_fold, y_train_fold)

    # Transform all data
    X_train_t = prep_fitted.transform(X_train_fold)
    X_unlabeled_t = prep_fitted.transform(X_unlabeled_fold)
    X_val_t = prep_fitted.transform(X_val_fold)

    # Combine labeled + unlabeled for this fold
    X_combined_fold = np.vstack([X_train_t, X_unlabeled_t])
    y_combined_fold = np.concatenate([y_train_fold.values, np.full(len(X_unlabeled_fold), -1)])

    # Train model (factory creates fresh instance)
    model = model_factory()
    model.fit(X_combined_fold, y_combined_fold)

    # Evaluate on validation fold
    y_pred = model.predict(X_val_t)
    y_proba = model.predict_proba(X_val_t)[:, 1]

    return {
        "f1": f1_score(y_val_fold, y_pred),
        "roc_auc": roc_auc_score(y_val_fold, y_proba),
        "pr_auc": average_precision_score(y_val_fold, y_proba),
        "precision": precision_score(y_val_fold, y_pred, zero_division=0),
        "recall": recall_score(y_val_fold, y_pred),
        "accuracy": accuracy_score(y_val_fold, y_pred),
        "unlabeled_used": len(X_unlabeled_fold),
    }


def train_semi_supervised_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_unlabeled_train: pd.DataFrame,
    groups_train: pd.Series,
    groups_unlabeled: pd.Series,
    preprocessing_pipeline: Pipeline,
    cv: StratifiedGroupKFold,
    supervised_best_estimators: dict,
    threshold: float,
) -> tuple[dict, dict]:
    """Train semi-supervised models using unlabeled data with proper CV.

    CRITICAL FIXES:
    1. No patient overlap between labeled and unlabeled data
    2. Custom CV loop that excludes validation patients from unlabeled data
    3. Each fold trains a fresh model (no pre-fitted model leakage)
    4. Preprocessing fit only on training fold, not validation fold

    Parameters
    ----------
    X_train : pd.DataFrame
        Labeled training features.
    y_train : pd.Series
        Training labels.
    X_unlabeled_train : pd.DataFrame
        Unlabeled training features (from non-overlapping patients).
    groups_train : pd.Series
        Patient groups for labeled data.
    groups_unlabeled : pd.Series
        Patient groups for unlabeled data.
    preprocessing_pipeline : Pipeline
        Preprocessing pipeline.
    cv : StratifiedGroupKFold
        Cross-validation splitter.
    supervised_best_estimators : dict
        Best models from supervised training.
    threshold : float
        Confidence threshold for Self-Training.

    Returns
    -------
    tuple[dict, dict]
        Tuple of (cv_results, best_estimators).
    """
    log_section(logging.getLogger(), "Semi-Supervised Learning (Leak-Free CV)")
    logging.info(f"Labeled: {len(X_train):,} | Unlabeled: {len(X_unlabeled_train):,}")
    logging.info(f"Self-Training threshold: {threshold:.2f}")

    # Verify no patient overlap
    patients_labeled = set(groups_train.unique())
    patients_unlabeled = set(groups_unlabeled.unique())
    overlap = patients_labeled & patients_unlabeled
    if overlap:
        logging.warning(f"Found {len(overlap)} overlapping patients! This should not happen.")
    else:
        logging.info("No patient overlap between labeled and unlabeled data")

    cv_results: dict[str, dict] = {}
    best_estimators: dict[str, Pipeline] = {}
    logging.info("Training Self-Training Models:")

    # Train semi-supervised models
    for model_name in ["XGBoost", "LogisticRegression"]:
        if model_name not in supervised_best_estimators:
            continue

        logging.info(f"  Training SelfTraining+{model_name}.")
        best_clf = supervised_best_estimators[model_name].named_steps["classifier"]
        base_estimator = clone(best_clf)
        fold_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups_train)):
            # Split labeled data
            X_train_fold = X_train.iloc[train_idx]
            y_train_fold = y_train.iloc[train_idx]
            X_val_fold = X_train.iloc[val_idx]
            y_val_fold = y_train.iloc[val_idx]

            # CExclude validation patients from unlabeled data
            val_patients = set(groups_train.iloc[val_idx].unique())
            unlabeled_fold_mask = ~groups_unlabeled.isin(val_patients)
            X_unlabeled_fold = X_unlabeled_train[unlabeled_fold_mask]

            # Model factory for this fold
            def model_factory():
                return SelfTrainingClassifier(
                    estimator=clone(base_estimator),
                    threshold=threshold,
                    max_iter=10,
                    verbose=False,
                )

            scores = train_semi_supervised_single_fold(
                X_train_fold,
                y_train_fold,
                X_unlabeled_fold,
                X_val_fold,
                y_val_fold,
                preprocessing_pipeline,
                model_factory,
            )
            fold_scores.append(scores)
            logging.info(
                f"\tFold {fold_idx + 1}: F1={scores['f1']:.4f}, "
                f"AUC={scores['roc_auc']:.4f}, "
                f"Unlabeled={scores['unlabeled_used']:,}"
            )

        # Aggregate fold scores
        model_key = f"SelfTraining+{model_name}"
        cv_results[model_key] = {
            metric: np.array([s[metric] for s in fold_scores])
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        }

        # Train final model on all data for predictions
        prep_fitted = preprocessing_pipeline.fit(X_train, y_train)
        X_train_t = prep_fitted.transform(X_train)
        X_unlabeled_t = prep_fitted.transform(X_unlabeled_train)
        X_combined = np.vstack([X_train_t, X_unlabeled_t])
        y_combined = np.concatenate([y_train.values, np.full(len(X_unlabeled_train), -1)])

        final_model = SelfTrainingClassifier(
            estimator=clone(base_estimator),
            threshold=threshold,
            max_iter=10,
            verbose=False,
        )
        final_model.fit(X_combined, y_combined)

        best_estimators[model_key] = Pipeline(
            [("preprocessing", prep_fitted), ("classifier", final_model)]
        )

        avg_f1 = cv_results[model_key]["f1"].mean()
        avg_auc = cv_results[model_key]["roc_auc"].mean()
        logging.info(f"{model_key} | F1: {avg_f1:.4f} | AUC: {avg_auc:.4f}")
        logging.info("")

    return cv_results, best_estimators


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    preprocessing_pipeline: Pipeline,
    cv: StratifiedGroupKFold,
    model_names: list[str],
    optimize_metric: str,
    random_state: int,
    config: dict[str, Any],
) -> tuple[dict, dict, dict]:
    """Train multiple models with GridSearchCV and return results.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    groups_train : pd.Series
        Training groups for GroupKFold.
    preprocessing_pipeline : Pipeline
        Preprocessing pipeline.
    cv : StratifiedGroupKFold
        Cross-validation splitter.
    model_names : list[str]
        List of model names to train.
    optimize_metric : str
        Metric to optimize for GridSearchCV.
    random_state : int
        Random seed.
    config : dict[str, Any]
        Configuration dictionary.

    Returns
    -------
    tuple[dict, dict, dict]
        Tuple of (cv_results, training_times, best_estimators).
    """

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    scoring = get_scoring_metrics()

    cv_results = {}
    training_times = {}
    best_estimators = {}

    log_section(logging.getLogger(), f"Training {len(model_names)} Supervised Models")
    logging.info(f"Optimizing for: {optimize_metric}")
    logging.info(f"Class weight (neg/pos): {scale_pos_weight:.2f}")

    # Train each model
    for model_name in model_names:
        start_time = time.time()

        # Create model-specific preprocessing pipeline
        model_type = "linear" if "Logistic" in model_name else "tree"
        model_preprocessing = create_preprocessing_pipeline(config, model_type=model_type)

        logging.info(f"\nTraining {model_name} (model_type: {model_type})")

        pipeline = create_model_pipeline(
            model_preprocessing,
            model_name,
            scale_pos_weight,
            random_state,
            config,
            model_type,
        )
        param_grid = get_param_grid(model_name, config)

        if param_grid:
            grid_search = GridSearchCV(
                pipeline,
                param_grid,
                scoring=scoring,
                refit=optimize_metric,
                cv=cv,
                n_jobs=-1,
                return_train_score=True,
                verbose=1,
            )
            grid_search.fit(X_train, y_train, groups=groups_train)

            best_estimators[model_name] = grid_search.best_estimator_

            # Extract best params CV results
            best_idx = grid_search.best_index_
            cv_results[model_name] = {
                metric: np.array(
                    [
                        grid_search.cv_results_[f"split{i}_test_{metric}"][best_idx]
                        for i in range(cv.n_splits)
                    ]
                )
                for metric in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "pr_auc",
                ]
            }
            cv_results[model_name]["best_params"] = grid_search.best_params_

            logging.info(f"{model_name} - Best params: {grid_search.best_params_}")
        else:
            cv_res = cross_validate(
                pipeline,
                X_train,
                y_train,
                groups=groups_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=-1,
            )
            best_estimators[model_name] = pipeline.fit(X_train, y_train)
            cv_results[model_name] = {
                metric: cv_res[f"test_{metric}"]
                for metric in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "pr_auc",
                ]
            }

        elapsed_time = time.time() - start_time
        training_times[model_name] = elapsed_time

        # Log results
        test_f1 = cv_results[model_name]["f1"].mean()
        test_roc = cv_results[model_name]["roc_auc"].mean()

        logging.info(
            f"  {model_name:25s} | F1: {test_f1:.4f} | "
            f"ROC-AUC: {test_roc:.4f} | {elapsed_time:.1f}s"
        )

    return cv_results, training_times, best_estimators
