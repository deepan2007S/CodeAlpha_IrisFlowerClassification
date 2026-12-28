"""
CodeAlpha Data Science Internship - Task 1: Iris Flower Classification
======================================================================
Classifies Iris flower species (setosa, versicolor, virginica) from sepal
and petal measurements using multiple Scikit-learn classification models.

Outputs saved to ./outputs/:
  - 01_species_distribution_and_features.png
  - 02_pairplot_features.png
  - 03_correlation_heatmap.png
  - 04_model_comparison.png
  - 05_confusion_matrix_and_importance.png
  - metrics.json
  - best_iris_model.pkl
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 140


def load_and_save_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load the official Iris dataset via Scikit-learn and save as CSV."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    rename_map = {
        "sepal length (cm)": "sepal_length_cm",
        "sepal width (cm)": "sepal_width_cm",
        "petal length (cm)": "petal_length_cm",
        "petal width (cm)": "petal_width_cm",
        "target": "target_id",
    }
    df = df.rename(columns=rename_map)
    df["species"] = df["target_id"].map(dict(enumerate(iris.target_names)))

    csv_path = DATA_DIR / "iris.csv"
    df.drop(columns=["target_id"]).to_csv(csv_path, index=False)

    feature_cols = [
        "sepal_length_cm",
        "sepal_width_cm",
        "petal_length_cm",
        "petal_width_cm",
    ]
    class_names = list(iris.target_names)
    return df, feature_cols, class_names


def perform_eda(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Print summary diagnostics and save EDA visualizations."""
    print("=" * 70)
    print("TASK 1: IRIS FLOWER CLASSIFICATION - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(f"Dataset shape         : {df.shape}")
    print(f"Missing values        : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows        : {int(df.duplicated(subset=feature_cols + ['species']).sum())}")
    print("\nSpecies distribution:")
    print(df["species"].value_counts().to_string())
    print("\nDescriptive statistics:")
    print(df[feature_cols].describe().round(3).to_string())

    # 1. Class distribution & feature boxplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    sns.countplot(
        data=df,
        x="species",
        hue="species",
        palette="viridis",
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Species Class Distribution", fontweight="bold")
    axes[0, 0].set_xlabel("Species")
    axes[0, 0].set_ylabel("Count")
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, padding=3)

    plot_positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
    nice_labels = {
        "sepal_length_cm": "Sepal Length (cm)",
        "sepal_width_cm": "Sepal Width (cm)",
        "petal_length_cm": "Petal Length (cm)",
        "petal_width_cm": "Petal Width (cm)",
    }
    for col, (r, c) in zip(feature_cols, plot_positions):
        sns.boxplot(
            data=df,
            x="species",
            y=col,
            hue="species",
            palette="viridis",
            legend=False,
            ax=axes[r, c],
        )
        axes[r, c].set_title(f"{nice_labels[col]} by Species", fontweight="bold")
        axes[r, c].set_xlabel("Species")
        axes[r, c].set_ylabel(nice_labels[col])

    # Summary scatter in bottom-right panel (petal length vs width)
    sns.scatterplot(
        data=df,
        x="petal_length_cm",
        y="petal_width_cm",
        hue="species",
        style="species",
        s=75,
        palette="viridis",
        ax=axes[1, 2],
    )
    axes[1, 2].set_title("Petal Length vs Petal Width", fontweight="bold")
    axes[1, 2].set_xlabel("Petal Length (cm)")
    axes[1, 2].set_ylabel("Petal Width (cm)")

    fig.suptitle("Iris Dataset - Exploratory Data Analysis", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_species_distribution_and_features.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Pairplot
    pair_df = df[feature_cols + ["species"]].rename(columns=nice_labels | {"species": "Species"})
    pair_grid = sns.pairplot(pair_df, hue="Species", palette="viridis", corner=True, diag_kind="kde")
    pair_grid.figure.suptitle("Pairwise Relationships Among Iris Features", y=1.02, fontweight="bold")
    pair_grid.figure.savefig(OUTPUT_DIR / "02_pairplot_features.png", bbox_inches="tight")
    plt.close(pair_grid.figure)

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df[feature_cols].rename(columns=nice_labels).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "rows": int(len(df)),
        "columns": int(len(feature_cols) + 1),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated(subset=feature_cols + ["species"]).sum()),
        "class_counts": {k: int(v) for k, v in df["species"].value_counts().items()},
    }


def train_and_evaluate(
    df: pd.DataFrame, feature_cols: list[str], class_names: list[str]
) -> dict:
    """Train 5 classification models, evaluate via CV and hold-out test set."""
    X = df[feature_cols].copy()
    y = df["target_id"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE),
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("model", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    fitted_models: dict[str, Pipeline] = {}

    print("\n" + "=" * 70)
    print("MODEL TRAINING & EVALUATION (80/20 Stratified Split + 5-Fold CV)")
    print("=" * 70)
    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1_macro = f1_score(y_test, preds, average="macro")

        fitted_models[name] = pipe
        results.append(
            {
                "model": name,
                "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
                "cv_std_accuracy": round(float(cv_scores.std()), 4),
                "test_accuracy": round(float(acc), 4),
                "test_f1_macro": round(float(f1_macro), 4),
            }
        )
        print(
            f"{name:24s} | CV Acc: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f}) "
            f"| Test Acc: {acc:.4f} | Test F1: {f1_macro:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["cv_mean_accuracy", "test_accuracy"], ascending=False
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    y_pred_best = best_model.predict(X_test)

    print("\n" + "-" * 70)
    print(f"Best Model Selected: {best_model_name}")
    print("-" * 70)
    report_text = classification_report(y_test, y_pred_best, target_names=class_names, digits=4)
    print(report_text)

    # Save best model artifact
    model_path = OUTPUT_DIR / "best_iris_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model_name": best_model_name,
                "pipeline": best_model,
                "feature_cols": feature_cols,
                "class_names": class_names,
            },
            f,
        )

    # 4. Model comparison chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(results_df))
    width = 0.36
    bars_cv = ax.bar(
        x - width / 2,
        results_df["cv_mean_accuracy"] * 100,
        width,
        yerr=results_df["cv_std_accuracy"] * 100,
        capsize=4,
        label="5-Fold CV Accuracy (%)",
        color="#2a9d8f",
    )
    bars_test = ax.bar(
        x + width / 2,
        results_df["test_accuracy"] * 100,
        width,
        label="Test Accuracy (%)",
        color="#264653",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=15, ha="right")
    ax.set_ylim(80, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Iris Classification - Model Performance Comparison", fontweight="bold", pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    for idx, row in results_df.iterrows():
        cv_val = row["cv_mean_accuracy"] * 100
        cv_err = row["cv_std_accuracy"] * 100
        test_val = row["test_accuracy"] * 100
        ax.text(idx - width / 2, cv_val + cv_err + 0.4, f"{cv_val:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(idx + width / 2, test_val + 0.4, f"{test_val:.1f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Confusion matrix + Random Forest feature importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"Confusion Matrix - {best_model_name}", fontweight="bold")
    axes[0].set_xlabel("Predicted Species")
    axes[0].set_ylabel("Actual Species")

    rf_pipe = fitted_models["Random Forest"]
    importances = rf_pipe.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame(
        {
            "Feature": ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"],
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=True)
    axes[1].barh(imp_df["Feature"], imp_df["Importance"], color="#2a9d8f")
    axes[1].set_title("Feature Importance (Random Forest)", fontweight="bold")
    axes[1].set_xlabel("Gini Importance")
    for idx, val in enumerate(imp_df["Importance"]):
        axes[1].text(val + 0.008, idx, f"{val:.3f}", va="center", fontsize=9)
    axes[1].set_xlim(0, max(imp_df["Importance"]) * 1.18)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_confusion_matrix_and_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Sample predictions on unseen flower measurements
    samples = pd.DataFrame(
        [
            [5.1, 3.5, 1.4, 0.2],
            [6.0, 2.9, 4.5, 1.5],
            [6.9, 3.1, 5.4, 2.1],
        ],
        columns=feature_cols,
    )
    sample_preds = best_model.predict(samples)
    sample_probas = best_model.predict_proba(samples)
    sample_outputs = []
    print("\nSample Predictions on Unseen Flowers:")
    for i, row in samples.iterrows():
        pred_label = class_names[int(sample_preds[i])]
        conf = float(sample_probas[i].max())
        sample_outputs.append(
            {
                "input": {k: float(v) for k, v in row.to_dict().items()},
                "predicted_species": pred_label,
                "confidence": round(conf, 4),
            }
        )
        print(
            f"  Sample {i+1}: {row.to_dict()} -> {pred_label} (confidence: {conf*100:.1f}%)"
        )

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model": best_model_name,
        "models": results_df.to_dict(orient="records"),
        "feature_importance_rf": {
            row["Feature"]: round(float(row["Importance"]), 4) for _, row in imp_df.iterrows()
        },
        "sample_predictions": sample_outputs,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "classification_report": classification_report(
            y_test, y_pred_best, target_names=class_names, output_dict=True
        ),
    }


def main() -> None:
    df, feature_cols, class_names = load_and_save_dataset()
    eda_summary = perform_eda(df, feature_cols)
    eval_summary = train_and_evaluate(df, feature_cols, class_names)

    summary = {"dataset": eda_summary, "evaluation": eval_summary}
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
