"""Evaluation utilities for model assessment."""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from utils.ml.logging_utils import log_section


def get_scoring_metrics() -> dict:
    """Define scoring metrics for cross-validation."""
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score),
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": make_scorer(average_precision_score),
    }


def evaluate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    label_names: tuple[str, str] = ("Non-Diabetic", "Diabetic"),
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate a fitted model: metrics, predictions, and probabilities."""
    y_pred = pipeline.predict(X)
    y_pred_proba = pipeline.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_pred_proba),
        "pr_auc": average_precision_score(y, y_pred_proba),
    }

    logging.info("EVAL | " + " | ".join(f"{k.upper()}: {v:.4f}" for k, v in metrics.items()))
    logging.info("\n" + classification_report(y, y_pred, target_names=label_names))
    return metrics, y_pred, y_pred_proba


def extract_feature_importance(
    pipeline: Pipeline, original_feature_names: list, top_n: int = 15
) -> pd.DataFrame:
    """Extract and display feature importance for tree-based models."""
    classifier = pipeline.named_steps.get("classifier")

    # CRITICAL: Unwrap semi-supervised models to access base estimator
    if hasattr(classifier, "estimator_"):
        model = classifier.estimator_  # SelfTrainingClassifier → base estimator
    else:
        model = classifier  # Direct classifier

    if not hasattr(model, "feature_importances_"):
        logging.info("Model does not support feature importance")
        return pd.DataFrame()

    log_section(logging.getLogger(), "Feature Importance")

    # Get feature names from preprocessing pipeline
    preprocessing_step = pipeline.named_steps["preprocessing"]
    feature_names = preprocessing_step[-2].feature_names_out_

    # Create importance dataframe
    importances = model.feature_importances_

    if len(feature_names) != len(importances):
        logging.warning(
            f"Feature mismatch: {len(feature_names)} names vs {len(importances)} importances"
        )
        feature_names = feature_names[: len(importances)]

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    )

    logging.info(f"Top {top_n} Most Important Features:")
    for _, row in importance_df.head(top_n).iterrows():
        logging.info(f"  {row['feature']:40s}: {row['importance']:.4f}")

    return importance_df


def results_to_dataframe(cv_results: dict, training_times: dict = None) -> pd.DataFrame:
    """Convert CV results dict to DataFrame for visualization.

    Parameters
    ----------
    cv_results : dict
        Dictionary of CV results for each model.
    training_times : dict, optional
        Dictionary of training times for each model.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with all results.
    """
    if training_times is None:
        training_times = {name: 0.0 for name in cv_results.keys()}

    summary_data = []
    for model_name, results in cv_results.items():
        summary_data.append(
            {
                "Model": model_name,
                "F1": results["f1"].mean(),
                "ROC-AUC": results["roc_auc"].mean(),
                "PR-AUC": results["pr_auc"].mean(),
                "Recall": results["recall"].mean(),
                "Precision": results["precision"].mean(),
                "Accuracy": results["accuracy"].mean(),
                "Time (s)": training_times.get(model_name, 0.0),
            }
        )

    return pd.DataFrame(summary_data).sort_values("F1", ascending=False)
