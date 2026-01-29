import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix

from utils.ml.medical_reference import ReferenceRange


def plot_distribution_with_reference(
    data: pd.Series,
    feature_name: str,
    reference_range: ReferenceRange | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot violin plot with medical reference range lines."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    plot_data = data.dropna()
    # q1, q3 = clean_data.quantile([0.01, 0.99])
    # plot_data = clean_data[(clean_data >= q1) & (clean_data <= q3)]

    # Create DataFrame for seaborn
    df = pd.DataFrame({feature_name: plot_data})

    # Violin plot
    sns.violinplot(data=df, y=feature_name, ax=ax, color="lightblue", inner="box")

    # Add reference range lines
    if reference_range:
        unit = reference_range.unit
        r = reference_range.get_range()

        if r.lower is not None:
            ax.axhline(
                r.lower,
                color="green",
                linestyle="--",
                linewidth=2,
                label=f"Lower normal: {r.lower}{unit}",
            )
        if r.upper is not None:
            ax.axhline(
                r.upper,
                color="blue",
                linestyle="--",
                linewidth=2,
                label=f"Upper normal: {r.upper}{unit}",
            )

        ax.set_ylabel(f"{feature_name} ({unit})")
    else:
        ax.set_ylabel(feature_name)

    ax.set_title(f"Distribution of {feature_name}")

    if reference_range:
        ax.legend(loc="upper right", fontsize=8)

    return ax


def plot_patient_diabetes_progression(
    df: pd.DataFrame,
    hba1c_range: ReferenceRange,
    glucose_range: ReferenceRange,
    n_examples: int = 3,
) -> None:
    """
    Plot temporal progression of HbA1c and fasting glucose for patients with changing diabetes status.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset with columns: patient_id, report_date_utc, diabetes, hba1c, fasting_blood_glucose
    hba1c_range : ReferenceRange
        Reference range object for HbA1c diabetes threshold
    glucose_range : ReferenceRange
        Reference range object for fasting glucose diabetes threshold
    n_examples : int, default=3
        Number of example patients to plot

    Returns
    -------
    None
        Displays matplotlib figure
    """
    # Extract thresholds and units from ReferenceRange objects
    hba1c_threshold = hba1c_range.get_range().upper
    hba1c_unit = hba1c_range.unit
    glucose_threshold = glucose_range.get_range().upper
    glucose_unit = glucose_range.unit

    # Find patients with changing diabetes status
    df_analysis = df[df["diabetes"].notna()].copy()
    patient_diabetes_changes = df_analysis.groupby("patient_id")["diabetes"].nunique()
    changing_patients = patient_diabetes_changes[patient_diabetes_changes > 1]

    # Select example patients
    n_examples = min(n_examples, len(changing_patients))
    example_patients = changing_patients.index[:n_examples]

    # Create subplots
    fig, axes = plt.subplots(n_examples, 2, figsize=(14, 9))
    if n_examples == 1:
        axes = axes.reshape(1, -1)

    for idx, patient_id in enumerate(example_patients):
        patient_data = (
            df_analysis[df_analysis["patient_id"] == patient_id]
            .sort_values("report_date_utc")
            .copy()
        )

        # --- LEFT PANEL: HbA1c ---
        ax_hba1c = axes[idx, 0]
        hba1c_data = (
            patient_data[["report_date_utc", "hba1c", "diabetes"]].dropna(subset=["hba1c"]).copy()
        )
        hba1c_data["Status"] = hba1c_data["diabetes"].map({0: "Non-diabetic", 1: "Diabetic"})

        if len(hba1c_data) > 0:
            # Scatter plot with status colors
            sns.scatterplot(
                data=hba1c_data,
                x="report_date_utc",
                y="hba1c",
                hue="Status",
                s=200,
                ax=ax_hba1c,
                palette={"Non-diabetic": "blue", "Diabetic": "red"},
            )
            # Trend line
            ax_hba1c.plot(
                hba1c_data["report_date_utc"],
                hba1c_data["hba1c"],
                color="gray",
                alpha=0.4,
                linewidth=2,
                zorder=0,
            )

        # Threshold line
        ax_hba1c.axhline(
            y=hba1c_threshold,
            color="red",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label=f"Threshold ({hba1c_threshold} {hba1c_unit})",
        )
        ax_hba1c.set(
            title=f"Patient {patient_id}: HbA1c Progression",
            xlabel="Visit Date",
            ylabel=f"HbA1c ({hba1c_unit})",
        )
        ax_hba1c.legend(loc="upper left", fontsize=8)
        ax_hba1c.grid(alpha=0.3)

        # --- RIGHT PANEL: Fasting Glucose ---
        ax_glucose = axes[idx, 1]
        glucose_data = (
            patient_data[["report_date_utc", "fasting_blood_glucose", "diabetes"]]
            .dropna(subset=["fasting_blood_glucose"])
            .copy()
        )
        glucose_data["Status"] = glucose_data["diabetes"].map({0: "Non-diabetic", 1: "Diabetic"})

        if len(glucose_data) > 0:
            # Scatter plot with status colors
            sns.scatterplot(
                data=glucose_data,
                x="report_date_utc",
                y="fasting_blood_glucose",
                hue="Status",
                s=200,
                ax=ax_glucose,
                marker="s",
                palette={"Non-diabetic": "blue", "Diabetic": "red"},
            )
            # Trend line
            ax_glucose.plot(
                glucose_data["report_date_utc"],
                glucose_data["fasting_blood_glucose"],
                color="gray",
                alpha=0.4,
                linewidth=2,
                zorder=0,
            )

        # Threshold line
        ax_glucose.axhline(
            y=glucose_threshold,
            color="orange",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label=f"Threshold ({glucose_threshold} {glucose_unit})",
        )
        ax_glucose.set(
            title=f"Patient {patient_id}: Fasting Glucose Progression",
            xlabel="Visit Date",
            ylabel=f"Fasting Glucose ({glucose_unit})",
        )
        ax_glucose.legend(loc="upper left", fontsize=8)
        ax_glucose.grid(alpha=0.3)

    plt.tight_layout()
    plt.suptitle(
        f"Temporal Diabetes Progression: {len(changing_patients):,} Patients with Status Change",
        y=1.00,
        fontsize=14,
        fontweight="bold",
    )
    plt.show()


def plot_label_distribution_comparison(
    df_screening: pd.DataFrame, df_confirmation: pd.DataFrame
) -> None:
    """
    Compare how labels differ between screening and confirmation approaches.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate percentages
    screening_pos = (df_screening["diabetes_outcome"] == 1).sum()
    screening_neg = (df_screening["diabetes_outcome"] == 0).sum()
    screening_total = screening_pos + screening_neg

    confirmation_pos = (df_confirmation["diabetes_outcome"] == 1).sum()
    confirmation_neg = (df_confirmation["diabetes_outcome"] == 0).sum()
    confirmation_total = confirmation_pos + confirmation_neg

    data = {
        "Screening\n(Future Diabetes)": [
            screening_neg / screening_total * 100,
            screening_pos / screening_total * 100,
        ],
        "Confirmation\n(Current Diabetes)": [
            confirmation_neg / confirmation_total * 100,
            confirmation_pos / confirmation_total * 100,
        ],
    }

    df_plot = pd.DataFrame(data, index=["Negative", "Positive"]).T

    df_plot.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["lightblue", "salmon"],
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
    )

    ax.set_xlabel("Percentage of Visits (%)", fontsize=12)
    ax.set_title(
        "Class Distribution: Screening vs Confirmation Models\n"
        + f"Screening: {screening_total:,} visits | Confirmation: {confirmation_total:,} visits",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(["Negative", "Positive"], loc="upper right", fontsize=10)
    ax.set_xlim(0, 100)

    # Add percentage labels
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", fontsize=11)

    plt.tight_layout()
    plt.show()


def plot_bivariate_comparison(
    df_screening: pd.DataFrame,
    df_confirmation: pd.DataFrame,
    features_to_plot: list[str],
    figsize: tuple[int, int] = (18, 16),
) -> None:
    """
    Plot feature distributions comparing screening and confirmation models.
    """
    n_features = len(features_to_plot)
    n_rows = (n_features + 2) // 3

    fig, axes = plt.subplots(n_rows, 3, figsize=figsize)
    axes = axes.flatten()

    for idx, feature in enumerate(features_to_plot):
        ax = axes[idx]

        # Prepare combined data
        plot_data = []

        for model_name, df in [
            ("Screening", df_screening),
            ("Confirmation", df_confirmation),
        ]:
            temp = df[[feature, "diabetes_outcome"]].dropna().copy()
            temp["Model"] = model_name
            temp["Status"] = temp["diabetes_outcome"].map({0: "Negative", 1: "Positive"})
            plot_data.append(temp)

        combined = pd.concat(plot_data, ignore_index=True)

        # Violin plot
        sns.violinplot(
            data=combined,
            x="Status",
            y=feature,
            hue="Model",
            ax=ax,
            palette={"Screening": "lightblue", "Confirmation": "lightcoral"},
            inner="quartile",
        )

        # Add median labels
        for model_idx, (model_name, df) in enumerate(
            [("Screening", df_screening), ("Confirmation", df_confirmation)]
        ):
            temp = df[[feature, "diabetes_outcome"]].dropna()
            medians = temp.groupby("diabetes_outcome")[feature].median()

            for status_idx, (status, median) in enumerate(medians.items()):
                x_pos = status_idx + (model_idx - 0.5) * 0.2
                color = "lightblue" if model_idx == 0 else "lightcoral"
                ax.text(
                    x_pos,
                    median,
                    f"{median:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7),
                )

        ax.set_title(feature.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    # Remove extra subplots
    for j in range(n_features, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.suptitle(
        "Bivariate Analysis: Feature Distributions by Diabetes Outcome",
        y=1.00,
        fontsize=14,
        fontweight="bold",
    )
    plt.show()


def plot_feature_correlations(
    df: pd.DataFrame, numeric_features: list[str], figsize: tuple[int, int] = (14, 12)
) -> pd.DataFrame:
    """
    Plot correlation heatmap and identify highly correlated feature pairs.
    """
    # Calculate correlation matrix
    corr_matrix = df[numeric_features].corr(method="spearman")

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # Plot heatmap
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson Correlation Coefficient", "shrink": 0.8},
        ax=ax,
        annot_kws={"fontsize": 9},
    )

    ax.set_title(
        "Feature Correlation Matrix\nAssessing Multicollinearity",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    plt.tight_layout()
    plt.show()


def plot_single_roc_curve(y_true, y_pred_proba, title="ROC Curve", ax=None):
    """Plot ROC curve using scikit-learn's display class.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_proba : array-like
        Predicted probabilities for the positive class.
    title : str, optional
        Plot title, by default "ROC Curve".
    ax : matplotlib.axes.Axes, optional
        Axes object to plot on, by default None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes object with the plot.
    """
    sns.set_style("whitegrid")

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # Use scikit-learn's built-in display
    RocCurveDisplay.from_predictions(
        y_true, y_pred_proba, ax=ax, name="Model", plot_chance_level=True
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    return ax


def plot_single_pr_curve(y_true, y_pred_proba, title="Precision-Recall Curve", ax=None):
    """Plot Precision-Recall curve using scikit-learn's display class.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_proba : array-like
        Predicted probabilities for the positive class.
    title : str, optional
        Plot title, by default "Precision-Recall Curve".
    ax : matplotlib.axes.Axes, optional
        Axes object to plot on, by default None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes object with the plot.
    """
    sns.set_style("whitegrid")

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # Use scikit-learn's built-in display
    PrecisionRecallDisplay.from_predictions(
        y_true, y_pred_proba, ax=ax, name="Model", plot_chance_level=True
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")

    return ax


def plot_roc_pr_side_by_side(y_true, y_pred_proba, suptitle="Model Performance"):
    """Plot ROC and Precision-Recall curves side by side.

    Parameters
    ----------
    y_true : array-like
        True binary labels.
    y_pred_proba : array-like
        Predicted probabilities for the positive class.
    suptitle : str, optional
        Figure suptitle, by default "Model Performance".

    Returns
    -------
    tuple[matplotlib.figure.Figure, array of matplotlib.axes.Axes]
        The figure and axes objects.
    """
    sns.set_style("whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    plot_single_roc_curve(y_true, y_pred_proba, title="ROC Curve", ax=axes[0])
    plot_single_pr_curve(y_true, y_pred_proba, title="Precision-Recall Curve", ax=axes[1])

    fig.suptitle(suptitle, fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    return fig, axes


def plot_confusion_matrix(
    y_true, y_pred, labels=["Non-Diabetic", "Diabetic"], title="Confusion Matrix"
):
    """Plot confusion matrix with percentages."""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )

    # Add percentages
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j + 0.5,
                i + 0.7,
                f"({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=10,
                color="gray",
            )

    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.show()

    return cm


def plot_feature_importance(pipeline, feature_names, top_n=15, title="Top Feature Importances"):
    """Plot feature importance for tree-based models."""
    classifier = pipeline.named_steps.get("classifier")

    # Handle semi-supervised models
    if hasattr(classifier, "estimator_"):
        model = classifier.estimator_
    else:
        model = classifier

    if not hasattr(model, "feature_importances_"):
        print("Model does not support feature importance")
        return None

    # Get feature names from preprocessing
    preprocessing_step = pipeline.named_steps["preprocessing"]
    transformed_feature_names = preprocessing_step[-2].feature_names_out_

    importances = model.feature_importances_

    # Create dataframe
    importance_df = pd.DataFrame(
        {
            "feature": transformed_feature_names[: len(importances)],
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    top_features = importance_df.head(top_n)

    ax.barh(range(len(top_features)), top_features["importance"], color="steelblue")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    return importance_df


def plot_model_comparison(results_df, metric="F1", title="Model Comparison"):
    """Plot model comparison by metric."""
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["lightcoral" if "Baseline" in m else "steelblue" for m in results_df["Model"]]

    ax.barh(range(len(results_df)), results_df[metric], color=colors)
    ax.set_yticks(range(len(results_df)))
    ax.set_yticklabels(results_df["Model"])
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric} Score", fontsize=12)
    ax.set_title(f"{title} by {metric}", fontsize=14, fontweight="bold", pad=20)
    ax.grid(axis="x", alpha=0.3)

    # Add values on bars
    for i, v in enumerate(results_df[metric]):
        ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.show()
