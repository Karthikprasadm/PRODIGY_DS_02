"""Titanic Survival Prediction pipeline with leak-free preprocessing and evaluation.

Runs EDA, compares a gender-only baseline and the original 6-feature Random Forest
against an upgraded Random Forest pipeline using engineered features (Has_Cabin,
Family_Size, Is_Alone, Title) and Embarked, saves publication-ready figures to
``outputs/``, and writes Kaggle test predictions to ``submission.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and generate predictions for the Titanic dataset."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display generated plots interactively instead of only saving to outputs/.",
    )
    return parser.parse_args()


def configure_matplotlib(show_plots: bool) -> None:
    if not show_plots:
        matplotlib.use("Agg")


# Default to headless backend at import time; main() handles --show cleanly.
ARGS = parse_args()
configure_matplotlib(ARGS.show)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "titanic"
OUTPUT_DIR = BASE_DIR / "outputs"
SUBMISSION_PATH = BASE_DIR / "submission.csv"

RANDOM_STATE = 42
COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}
TITLE_NORMALIZATION = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}

ORIGINAL_NUMERIC_FEATURES = ["Pclass", "Age", "Fare", "Family_Size", "Has_Cabin"]
ORIGINAL_CATEGORICAL_FEATURES = ["Sex"]

UPGRADED_NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "Fare",
    "Family_Size",
    "Has_Cabin",
    "Is_Alone",
]
UPGRADED_CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]

PRIMARY_COLOR = "#1f4e79"
SECONDARY_COLOR = "#2b8c7e"
NEGATIVE_COLOR = "#c0392b"
ACCENT_COLOR = "#d95f02"


class GenderBaselineClassifier(BaseEstimator, ClassifierMixin):
    """Simple rule-based baseline predicting survival solely from Sex == 'female'."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "GenderBaselineClassifier":
        self.classes_ = np.unique(y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["Sex"].astype(str).str.lower() == "female").astype(int).to_numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        pos = self.predict(X).astype(float)
        return np.column_stack([1.0 - pos, pos])


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, stateless engineered features without data leakage."""
    out = df.copy()
    out["Has_Cabin"] = out["Cabin"].notna().astype(int)
    out["Family_Size"] = out["SibSp"] + out["Parch"] + 1
    out["Is_Alone"] = (out["Family_Size"] == 1).astype(int)

    extracted_title = (
        out["Name"]
        .str.extract(r",\s*([^\.]+)\.", expand=False)
        .str.strip()
        .replace(TITLE_NORMALIZATION)
    )
    out["Title"] = extracted_title.where(extracted_title.isin(COMMON_TITLES), "Rare")
    return out


def build_original_rf_pipeline() -> Pipeline:
    """Build a leak-free version of the original 6-feature Random Forest model."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), ORIGINAL_NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                        ),
                    ]
                ),
                ORIGINAL_CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
            ),
        ]
    )


def build_upgraded_rf_pipeline() -> Pipeline:
    """Build the upgraded Random Forest pipeline with full imputation and encoding."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), UPGRADED_NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                UPGRADED_CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def clean_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names to readable chart labels."""
    name = raw_name.replace("num__", "").replace("cat__", "")
    for prefix in ("Title_", "Sex_", "Embarked_"):
        if name.startswith(prefix):
            group = prefix[:-1]
            value = name[len(prefix) :]
            if group == "Sex":
                value = value.capitalize()
            return f"{group}: {value}"
    return name.replace("_", " ")


def evaluate_gender_baseline_cv(
    df: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> dict[str, float | str]:
    """Evaluate the rule-based Sex == 'female' baseline on the same CV splits."""
    accs, f1s, aucs = [], [], []
    baseline = GenderBaselineClassifier()
    for tr_idx, va_idx in cv.split(df, y):
        baseline.fit(df.iloc[tr_idx], y.iloc[tr_idx])
        y_va = y.iloc[va_idx]
        y_pred = baseline.predict(df.iloc[va_idx])
        y_proba = baseline.predict_proba(df.iloc[va_idx])[:, 1]
        accs.append(accuracy_score(y_va, y_pred))
        f1s.append(f1_score(y_va, y_pred))
        aucs.append(roc_auc_score(y_va, y_proba))
    return {
        "model": "Gender Baseline",
        "cv_accuracy": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_f1": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s)),
        "cv_roc_auc": float(np.mean(aucs)),
        "cv_roc_auc_std": float(np.std(aucs)),
    }


def print_dataset_summary(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    train_df: pd.DataFrame,
    gender_sub: pd.DataFrame,
) -> None:
    """Print dataset dimensions, missing values, and class balance."""
    print("=" * 72)
    print("DATASET OVERVIEW")
    print("=" * 72)
    print(f"Train shape (raw):       {train_raw.shape[0]} rows x {train_raw.shape[1]} columns")
    print(f"Test shape (raw):        {test_raw.shape[0]} rows x {test_raw.shape[1]} columns")
    print(f"Gender submission shape: {gender_sub.shape[0]} rows x {gender_sub.shape[1]} columns")

    train_nulls = train_raw.isna().sum()
    train_nulls = train_nulls[train_nulls > 0]
    test_nulls = test_raw.isna().sum()
    test_nulls = test_nulls[test_nulls > 0]

    print("\nMissing values (train):")
    for col, count in train_nulls.items():
        print(f"  - {col:<10s}: {count:3d} ({count / len(train_raw):.1%})")

    print("\nMissing values (test):")
    for col, count in test_nulls.items():
        print(f"  - {col:<10s}: {count:3d} ({count / len(test_raw):.1%})")

    survived_counts = train_raw["Survived"].value_counts().sort_index()
    print("\nTraining target distribution:")
    print(
        f"  - Did Not Survive (0): {survived_counts[0]} "
        f"({survived_counts[0] / len(train_raw):.2%})"
    )
    print(
        f"  - Survived (1):        {survived_counts[1]} "
        f"({survived_counts[1] / len(train_raw):.2%})"
    )

    print("\nEngineered Title distribution (train):")
    for title, count in train_df["Title"].value_counts().items():
        print(f"  - {title:<8s}: {count:3d}")


def save_eda_overview(train_df: pd.DataFrame, output_path: Path, show: bool) -> None:
    """Create and save a 2x2 EDA survival overview figure."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    fig.suptitle(
        "Titanic Survival — Exploratory Data Analysis (n = 891)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Survival Count
    ax = axes[0, 0]
    surv_plot = train_df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    order = ["Did Not Survive", "Survived"]
    sns.countplot(
        x=surv_plot,
        hue=surv_plot,
        order=order,
        hue_order=order,
        palette=[NEGATIVE_COLOR, SECONDARY_COLOR],
        legend=False,
        ax=ax,
    )
    ax.set_title("Survival Count", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Passengers")
    ax.set_ylim(0, len(train_df) * 0.72)
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 12,
                f"{int(h)} ({h / len(train_df):.1%})",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    # 2. Survival Rate by Sex
    ax = axes[0, 1]
    sex_order = ["female", "male"]
    sns.barplot(
        data=train_df,
        x="Sex",
        y="Survived",
        hue="Sex",
        order=sex_order,
        hue_order=sex_order,
        palette=[SECONDARY_COLOR, PRIMARY_COLOR],
        errorbar=None,
        legend=False,
        ax=ax,
    )
    ax.set_title("Survival Rate by Sex", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sex")
    ax.set_ylabel("Survival Rate")
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Female", "Male"])
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.025,
                f"{h:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    # 3. Survival Rate by Passenger Class
    ax = axes[1, 0]
    pclass_order = [1, 2, 3]
    sns.barplot(
        data=train_df,
        x="Pclass",
        y="Survived",
        hue="Pclass",
        order=pclass_order,
        hue_order=pclass_order,
        palette=[PRIMARY_COLOR, "#4c7ea8", "#89abc7"],
        errorbar=None,
        legend=False,
        ax=ax,
    )
    ax.set_title("Survival Rate by Passenger Class", fontsize=12, fontweight="bold")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate")
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.025,
                f"{h:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    # 4. Age Distribution by Survival (non-missing raw ages to avoid median spike)
    ax = axes[1, 1]
    age_df = train_df.dropna(subset=["Age"]).copy()
    age_df["Outcome"] = age_df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    sns.histplot(
        data=age_df,
        x="Age",
        hue="Outcome",
        hue_order=["Did Not Survive", "Survived"],
        bins=30,
        kde=True,
        alpha=0.45,
        palette={"Did Not Survive": NEGATIVE_COLOR, "Survived": SECONDARY_COLOR},
        ax=ax,
    )
    ax.set_title(
        f"Age Distribution by Survival (known ages, n = {len(age_df)})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Passengers")
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Outcome")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    acc: float,
    f1: float,
    output_path: Path,
    show: bool,
) -> None:
    """Save a validation confusion matrix heatmap with counts and row percentages."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot = np.array(
        [
            [f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.0,
        linecolor="white",
        xticklabels=["Did Not Survive (0)", "Survived (1)"],
        yticklabels=["Did Not Survive (0)", "Survived (1)"],
        annot_kws={"size": 12, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(
        "Validation Confusion Matrix — Upgraded Random Forest\n"
        f"(80/20 Stratified Hold-out, n = {len(y_true)} | Acc: {acc:.2%}, F1: {f1:.4f})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def save_feature_importance(
    pipeline: Pipeline, output_path: Path, show: bool, top_n: int = 15
) -> list[tuple[str, float]]:
    """Plot and save top Random Forest feature importances."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf: RandomForestClassifier = pipeline.named_steps["classifier"]

    raw_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_
    imp_df = (
        pd.DataFrame(
            {
                "Feature": [clean_feature_name(name) for name in raw_names],
                "Importance": importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    sns.barplot(
        data=imp_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette=sns.color_palette("crest_r", n_colors=len(imp_df)),
        legend=False,
        ax=ax,
    )
    ax.set_title(
        f"Top {len(imp_df)} Feature Importances — Upgraded Random Forest Pipeline",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=10.5)
    ax.set_ylabel("")
    max_imp = imp_df["Importance"].max()
    ax.set_xlim(0, max_imp * 1.18)
    for container in ax.containers:
        for bar in container:
            w = bar.get_width()
            ax.text(
                w + max_imp * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}",
                va="center",
                ha="left",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return list(zip(imp_df["Feature"], imp_df["Importance"]))


def save_model_comparison(
    summary_rows: list[dict[str, float | str]], output_path: Path, show: bool
) -> None:
    """Save grouped bar chart comparing CV Accuracy and CV ROC-AUC across models."""
    comp_df = pd.DataFrame(summary_rows)
    x = np.arange(len(comp_df))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    bars_acc = ax.bar(
        x - width / 2,
        comp_df["cv_accuracy"],
        width,
        yerr=comp_df["cv_accuracy_std"],
        capsize=4,
        color=PRIMARY_COLOR,
        edgecolor="white",
        label="5-Fold CV Accuracy",
        error_kw={"ecolor": "#444444", "elinewidth": 1.2},
    )
    bars_auc = ax.bar(
        x + width / 2,
        comp_df["cv_roc_auc"],
        width,
        yerr=comp_df["cv_roc_auc_std"],
        capsize=4,
        color=ACCENT_COLOR,
        edgecolor="white",
        label="5-Fold CV ROC-AUC",
        error_kw={"ecolor": "#444444", "elinewidth": 1.2},
    )

    ax.set_title(
        "Model Comparison — 5-Fold Stratified Cross-Validation",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.60, 0.96)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model"], fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)

    for bars, stds in [
        (bars_acc, comp_df["cv_accuracy_std"].to_numpy()),
        (bars_auc, comp_df["cv_roc_auc_std"].to_numpy()),
    ]:
        for bar, std in zip(bars, stds):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + std + 0.008,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.text(
        0.5,
        0.01,
        "Note: Error bars show ±1 SD across 5 stratified folds. "
        "Gender baseline ROC-AUC uses binary predictions.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def evaluate_cv(
    name: str,
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, float | str]:
    """Run 5-fold stratified CV and return mean/std metrics."""
    scores = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "f1", "roc_auc"],
        n_jobs=1,
    )
    return {
        "model": name,
        "cv_accuracy": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_f1": float(scores["test_f1"].mean()),
        "cv_f1_std": float(scores["test_f1"].std()),
        "cv_roc_auc": float(scores["test_roc_auc"].mean()),
        "cv_roc_auc_std": float(scores["test_roc_auc"].std()),
    }


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_raw = pd.read_csv(DATA_DIR / "test.csv")
    gender_sub = pd.read_csv(DATA_DIR / "gender_submission.csv")

    train_df = engineer_features(train_raw)
    test_df = engineer_features(test_raw)

    print_dataset_summary(train_raw, test_raw, train_df, gender_sub)

    # Save EDA overview figure
    eda_path = OUTPUT_DIR / "eda_survival_overview.png"
    save_eda_overview(train_df, eda_path, ARGS.show)

    y_train = train_df["Survived"]

    # Gender-only baseline on full training set (matches original report: 78.68%)
    gender_baseline = GenderBaselineClassifier()
    gender_baseline.fit(train_df, y_train)
    gender_train_acc = accuracy_score(y_train, gender_baseline.predict(train_df))

    # 5-fold Stratified Cross-Validation comparison
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    original_pipe = build_original_rf_pipeline()
    upgraded_pipe = build_upgraded_rf_pipeline()

    cv_results = [
        evaluate_gender_baseline_cv(train_df, y_train, cv),
        evaluate_cv("Original 6-Feature RF", original_pipe, train_df, y_train, cv),
        evaluate_cv("Upgraded RF Pipeline", upgraded_pipe, train_df, y_train, cv),
    ]

    print("\n" + "=" * 72)
    print("BASELINE & 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 72)
    print(f"Gender-only baseline (full train set accuracy): {gender_train_acc:.2%}\n")
    print(f"{'Model':<24s} | {'CV Accuracy':<17s} | {'CV F1':<15s} | {'CV ROC-AUC':<15s}")
    print("-" * 78)
    for row in cv_results:
        print(
            f"{row['model']:<24s} | "
            f"{row['cv_accuracy']:.2%} ± {row['cv_accuracy_std']:.2%} | "
            f"{row['cv_f1']:.4f} ± {row['cv_f1_std']:.4f} | "
            f"{row['cv_roc_auc']:.4f} ± {row['cv_roc_auc_std']:.4f}"
        )

    # Save model comparison chart
    comp_path = OUTPUT_DIR / "model_comparison.png"
    save_model_comparison(cv_results, comp_path, ARGS.show)

    # Hold-out 80/20 stratified validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        train_df,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    orig_holdout_pipe = build_original_rf_pipeline()
    orig_holdout_pipe.fit(X_tr, y_tr)
    orig_val_pred = orig_holdout_pipe.predict(X_val)
    orig_val_proba = orig_holdout_pipe.predict_proba(X_val)[:, 1]

    upg_holdout_pipe = build_upgraded_rf_pipeline()
    upg_holdout_pipe.fit(X_tr, y_tr)
    val_pred = upg_holdout_pipe.predict(X_val)
    val_proba = upg_holdout_pipe.predict_proba(X_val)[:, 1]

    val_acc = accuracy_score(y_val, val_pred)
    val_prec = precision_score(y_val, val_pred)
    val_rec = recall_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred)
    val_auc = roc_auc_score(y_val, val_proba)
    cm = confusion_matrix(y_val, val_pred)

    print("\n" + "=" * 72)
    print("HOLD-OUT VALIDATION (80/20 STRATIFIED SPLIT, random_state=42)")
    print("=" * 72)
    print(f"Train split: {len(X_tr)} rows | Validation split: {len(X_val)} rows")
    print(
        f"\nOriginal 6-Feature RF -> "
        f"Accuracy: {accuracy_score(y_val, orig_val_pred):.2%}, "
        f"F1: {f1_score(y_val, orig_val_pred):.4f}, "
        f"ROC-AUC: {roc_auc_score(y_val, orig_val_proba):.4f}"
    )
    print(
        f"Upgraded RF Pipeline  -> "
        f"Accuracy: {val_acc:.2%}, "
        f"Precision: {val_prec:.4f}, "
        f"Recall: {val_rec:.4f}, "
        f"F1: {val_f1:.4f}, "
        f"ROC-AUC: {val_auc:.4f}"
    )
    print("\nConfusion Matrix (rows=True, cols=Predicted):")
    print(cm)
    print("\nClassification Report (Upgraded RF Pipeline):")
    print(
        classification_report(
            y_val,
            val_pred,
            target_names=["Did Not Survive (0)", "Survived (1)"],
            digits=4,
        )
    )

    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    save_confusion_matrix(y_val, val_pred, val_acc, val_f1, cm_path, ARGS.show)

    # Fit final upgraded pipeline on full training data
    final_pipeline = build_upgraded_rf_pipeline()
    final_pipeline.fit(train_df, y_train)

    imp_path = OUTPUT_DIR / "feature_importance.png"
    top_features = save_feature_importance(final_pipeline, imp_path, ARGS.show, top_n=15)

    print("=" * 72)
    print("TOP 10 FEATURE IMPORTANCES (FULL-DATA UPGRADED RF PIPELINE)")
    print("=" * 72)
    for rank, (feat, score) in enumerate(top_features[:10], start=1):
        print(f"  {rank:2d}. {feat:<16s} {score:.4f}")

    # Generate and validate test submission
    test_preds = final_pipeline.predict(test_df).astype(int)
    submission = pd.DataFrame(
        {
            "PassengerId": test_df["PassengerId"].astype(int),
            "Survived": test_preds,
        }
    )
    submission.to_csv(SUBMISSION_PATH, index=False)

    # Verify alignment with gender_submission.csv
    aligned = submission.merge(
        gender_sub,
        on="PassengerId",
        suffixes=("_pred", "_gender"),
        how="inner",
    )
    agreement = (aligned["Survived_pred"] == aligned["Survived_gender"]).mean()
    sub_counts = submission["Survived"].value_counts().sort_index()
    gender_counts = gender_sub["Survived"].value_counts().sort_index()

    print("\n" + "=" * 72)
    print("SUBMISSION SUMMARY")
    print("=" * 72)
    print(f"Saved:            {SUBMISSION_PATH.name} ({len(submission)} rows, columns={list(submission.columns)})")
    print(f"Missing values:   {int(submission.isna().sum().sum())}")
    print(f"Unique values:    {sorted(submission['Survived'].unique().tolist())}")
    print(
        f"Predicted counts: Did Not Survive (0) = {sub_counts.get(0, 0)} "
        f"({sub_counts.get(0, 0) / len(submission):.1%}), "
        f"Survived (1) = {sub_counts.get(1, 0)} "
        f"({sub_counts.get(1, 0) / len(submission):.1%})"
    )
    print(
        f"Gender sub counts: Did Not Survive (0) = {gender_counts.get(0, 0)}, "
        f"Survived (1) = {gender_counts.get(1, 0)}"
    )
    print(
        f"Agreement vs gender_submission.csv: {agreement:.2%} "
        f"({int((aligned['Survived_pred'] == aligned['Survived_gender']).sum())}/{len(aligned)} rows)"
    )

    print("\nSaved figures:")
    for fig_path in [eda_path, cm_path, imp_path, comp_path]:
        print(f"  - outputs/{fig_path.name} ({fig_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
