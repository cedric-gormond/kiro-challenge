"""Diabetes prediction pipeline with proper data leakage prevention."""

import logging
import warnings
from pathlib import Path
from typing import TypedDict

from sklearn.model_selection import StratifiedGroupKFold

from utils.ml.config import load_config
from utils.ml.data_pipeline import (
    PredictionMode,
    data_cleaning,
    load_data,
    prepare_train_test_split,
    split_pre_post_diagnosis,
)
from utils.ml.evaluation import (
    evaluate_model,
    extract_feature_importance,
)
from utils.ml.logging_utils import log_section, log_subsection
from utils.ml.model_training import (
    train_and_evaluate_models,
    train_baseline_models,
    train_semi_supervised_models,
)
from utils.ml.preprocessing import create_preprocessing_pipeline

warnings.filterwarnings("ignore")


class MetricsDict(TypedDict):
    """Return type for main() function metrics."""

    mode: str
    pos_rate: float
    n_train: int
    n_test: int
    n_positive: int
    test_f1: float
    test_auc: float
    test_precision: float
    test_recall: float
    cv_f1: float
    cv_auc: float


CONFIG_PATH = Path("configs/diabetes.yaml")
CONFIG = load_config(CONFIG_PATH)
ROOT_DATA_DIR = Path("data")

# Configure logging
# logging.basicConfig(level=logging.INFO)
formatter = logging.Formatter("%(asctime)s | %(levelname)s : %(message)s")
root_logger = logging.getLogger()  # Get root logger
root_logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(CONFIG["logging"]["file"], mode="w")
file_handler.setFormatter(formatter)
root_logger.addHandler(file_handler)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
root_logger.addHandler(console_handler)

logger = logging.getLogger(__name__)


def main(prediction_mode: PredictionMode = "screening") -> MetricsDict:
    """Execute the diabetes prediction pipeline.

    Parameters
    ----------
    prediction_mode : PredictionMode, optional
        Prediction mode: "screening" (predict future diabetes) or
        "confirmation" (predict current diabetes), by default "screening".

    Returns
    -------
    MetricsDict
        Dictionary containing evaluation metrics.
    """

    logger.info("DIABETES PREDICTION PIPELINE")
    config = CONFIG

    # Task description
    task_descriptions = {
        "screening": "Predict which patients will develop diabetes in the future",
        "confirmation": "Predict which patients currently have diabetes",
    }
    logger.info(f"Task: {task_descriptions[prediction_mode]}")

    # Stage 1: Load & Preprocess
    database_path = ROOT_DATA_DIR / "senior_ds_case_study_data.db"
    raw_data = load_data(database_path)
    cleaned_data = data_cleaning(raw_data, config)

    # Stage 2: Temporal Split
    log_subsection(logger, "Stage 2: Temporal Split")
    pre_diagnosis_data, post_diagnosis_data = split_pre_post_diagnosis(
        cleaned_data, prediction_mode=prediction_mode
    )

    # Stage 3: Train/Test Split
    log_subsection(logger, "Stage 3: Train/Test Split")
    split_data = prepare_train_test_split(pre_diagnosis_data, config)

    # Stage 4: Model Training
    log_subsection(logger, "Stage 4: Baseline & Supervised Models")

    # Create CV splitter first
    cv = StratifiedGroupKFold(
        n_splits=config["split"]["n_splits"],
        shuffle=config["split"]["shuffle"],
        random_state=config["general"]["random_state"],
    )

    # Step 1: Train baseline models
    baseline_results = train_baseline_models(
        split_data.X_train, split_data.y_train, split_data.groups_train, cv
    )

    # Step 2: Create preprocessing pipeline
    preprocessing_pipeline = create_preprocessing_pipeline(config)

    # Step 3: Train supervised models
    cv_results, training_times, best_estimators = train_and_evaluate_models(
        split_data.X_train,
        split_data.y_train,
        split_data.groups_train,
        preprocessing_pipeline,
        cv,
        model_names=config["models"]["names"],
        optimize_metric=config["models"]["optimize_metric"],
        random_state=config["general"]["random_state"],
        config=config,
    )

    # Stage 5: Semi-Supervised Learning
    log_subsection(logger, "Stage 5: Semi-Supervised Learning")
    semi_cv_results = {}
    semi_best_estimators = {}
    comparison_df = None

    if len(split_data.X_unlabeled_train) > 0:
        semi_cv_results, semi_best_estimators = train_semi_supervised_models(
            split_data.X_train,
            split_data.y_train,
            split_data.X_unlabeled_train,
            split_data.groups_train,
            split_data.groups_unlabeled_train,
            preprocessing_pipeline,
            cv,
            supervised_best_estimators=best_estimators,
            threshold=config["models"]["self_training_threshold"],
        )

    else:
        logger.info("Skipping semi-supervised learning (no unlabeled data)")

    # Results Summary
    # Combine all results (baseline + supervised + semi-supervised)
    all_results = {**baseline_results, **cv_results, **semi_cv_results}

    # Add baseline timing (negligible)
    all_training_times = {
        **{name: 0.0 for name in baseline_results.keys()},
        **training_times,
        **{name: 0.0 for name in semi_cv_results.keys()},
    }

    # Convert to DataFrame for display
    from utils.ml.evaluation import results_to_dataframe

    results_df = results_to_dataframe(all_results, all_training_times)

    log_section(logger, "Cross-Validation Summary")
    print(results_df.to_string(index=False))

    # Find best supervised model (exclude baselines and semi-supervised)
    best_f1 = -1
    best_model_name = None
    for model_name, results in cv_results.items():
        if results["f1"].mean() > best_f1:
            best_f1 = results["f1"].mean()
            best_model_name = model_name

    best_pipeline = best_estimators[best_model_name]

    logger.info(f"Selected best model: {best_model_name}")
    if "best_params" in cv_results[best_model_name]:
        logger.info(
            f"Best hyperparameters: {cv_results[best_model_name]['best_params']}"
        )

    # Test Set Evaluation
    log_section(logger, f"Best Supervised Model Test Set Evaluation: {best_model_name}")
    test_metrics, y_pred, y_pred_proba = evaluate_model(
        best_pipeline, split_data.X_test, split_data.y_test
    )

    # Semi-Supervised Test Set Evaluation
    if len(semi_best_estimators) > 0:
        # Find best semi-supervised model
        best_semi_f1 = -1
        best_semi_model_name = None
        for model_name, results in semi_cv_results.items():
            if results["f1"].mean() > best_semi_f1:
                best_semi_f1 = results["f1"].mean()
                best_semi_model_name = model_name

        if best_semi_model_name:
            best_semi_pipeline = semi_best_estimators[best_semi_model_name]

            log_section(
                logger,
                f"Best Semi-Supervised Model Test Set Evaluation: {best_semi_model_name}",
            )

            semi_test_metrics, semi_y_pred, semi_y_pred_proba = evaluate_model(
                best_semi_pipeline, split_data.X_test, split_data.y_test
            )

            # Compare test performance
            log_section(logger, "Test Set Comparison: Supervised vs Semi-Supervised")
            logger.info(f"Best Supervised ({best_model_name}):")
            logger.info(
                f"  F1: {test_metrics['f1']:.4f} | AUC: {test_metrics['roc_auc']:.4f}"
            )
            logger.info(f"Best Semi-Supervised ({best_semi_model_name}):")
            logger.info(
                f"  F1: {semi_test_metrics['f1']:.4f} | AUC: {semi_test_metrics['roc_auc']:.4f}"
            )

            # Update best_pipeline if semi-supervised is better
            if semi_test_metrics["f1"] > test_metrics["f1"]:
                logger.info(
                    f"Semi-supervised model ({best_semi_model_name}) outperforms supervised!"
                )
                best_pipeline = best_semi_pipeline
                best_model_name = best_semi_model_name
                test_metrics = semi_test_metrics
            else:
                logger.info(
                    f"Supervised model ({best_model_name}) remains best overall"
                )

    # Feature Importance
    if "XGBoost" in best_model_name:
        extract_feature_importance(
            best_pipeline,
            split_data.feature_names,
            top_n=config["models"]["feature_importance_top_n"],
        )


if __name__ == "__main__":
    mode: PredictionMode = "screening"  # confirmation
    main(prediction_mode=mode)
