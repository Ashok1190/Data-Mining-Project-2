"""Compare machine-learning classifiers for cardiovascular disease prediction."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
TARGET = "cardio"
FEATURE_COLUMNS = [
    "age_years",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]
INPUT_COLUMNS = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    TARGET,
]
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Load the semicolon-separated source and remove invalid records."""
    data = pd.read_csv(path, sep=";")
    missing_columns = sorted(set(INPUT_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    original_rows = len(data)
    if "id" in data.columns:
        duplicate_ids = int(data["id"].duplicated().sum())
        data = data.drop_duplicates(subset="id", keep="first")
    else:
        duplicate_ids = 0
        data = data.drop_duplicates()

    data = data.loc[:, INPUT_COLUMNS].copy()
    for column in INPUT_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    before_missing_filter = len(data)
    data = data.dropna(subset=INPUT_COLUMNS)
    missing_rows = before_missing_filter - len(data)

    before_measurement_filter = len(data)
    valid_measurements = (
        data["age"].ge(0)
        & data["height"].between(100, 250)
        & data["weight"].between(30, 300)
        & data["ap_hi"].between(60, 250)
        & data["ap_lo"].between(30, 200)
        & data["ap_hi"].gt(data["ap_lo"])
    )
    data = data.loc[valid_measurements].copy()
    invalid_measurements = before_measurement_filter - len(data)

    before_code_filter = len(data)
    valid_codes = (
        data["gender"].isin([1, 2])
        & data["cholesterol"].isin([1, 2, 3])
        & data["gluc"].isin([1, 2, 3])
        & data[["smoke", "alco", "active", TARGET]].isin([0, 1]).all(axis=1)
    )
    data = data.loc[valid_codes].copy()
    invalid_codes = before_code_filter - len(data)

    data["age_years"] = data.pop("age") / 365.25
    labels = data.pop(TARGET).astype(int)
    features = data.loc[:, FEATURE_COLUMNS].astype(float)
    if features.empty:
        raise ValueError("No valid records remain after data cleaning.")

    cleaning_summary = {
        "input_rows": original_rows,
        "duplicate_ids_removed": duplicate_ids,
        "missing_or_non_numeric_removed": missing_rows,
        "invalid_measurements_removed": invalid_measurements,
        "invalid_category_codes_removed": invalid_codes,
        "clean_rows": len(features),
    }
    return features, labels, cleaning_summary


def build_models(seed: int) -> dict[str, object]:
    """Create the four requested classifiers and their required scaling pipelines."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            random_state=seed,
        ),
        "Naive Bayes": GaussianNB(),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
        ),
        "ANN": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                max_iter=150,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }


def evaluate_test_set(
    labels: pd.Series, predictions: np.ndarray
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def safe_name(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


def run_experiment(
    data_path: Path,
    output_dir: Path,
    seed: int,
    test_size: float,
    cv_folds: int,
    cv_samples: int,
) -> pd.DataFrame:
    features, labels, cleaning = load_and_clean_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    sample_count = min(cv_samples, len(x_train))
    if sample_count < len(x_train):
        x_cv, _, y_cv, _ = train_test_split(
            x_train,
            y_train,
            train_size=sample_count,
            random_state=seed,
            stratify=y_train,
        )
    else:
        x_cv, y_cv = x_train, y_train
    if y_cv.value_counts().min() < cv_folds:
        raise ValueError(
            f"Cross-validation needs at least {cv_folds} examples of each class "
            f"in its sample; found {y_cv.value_counts().to_dict()}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    cross_validator = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=seed,
    )
    cv_rows = []
    test_rows = []
    fitted_models = {}

    for model_name, model in build_models(seed).items():
        print(f"Cross-validating {model_name} ({sample_count:,} training records)...")
        cv_scores = cross_validate(
            model,
            x_cv,
            y_cv,
            cv=cross_validator,
            scoring=SCORING,
            n_jobs=1,
            error_score="raise",
        )
        cv_row: dict[str, str | float] = {"model": model_name}
        for metric in SCORING:
            values = cv_scores[f"test_{metric}"]
            cv_row[f"{metric}_mean"] = float(np.mean(values))
            cv_row[f"{metric}_std"] = float(np.std(values, ddof=1))
        cv_rows.append(cv_row)

        print(f"Training {model_name} on {len(x_train):,} records...")
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        test_rows.append({"model": model_name, **evaluate_test_set(y_test, predictions)})
        fitted_models[model_name] = model

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        pd.DataFrame(
            matrix,
            index=["actual_non_disease", "actual_disease"],
            columns=["predicted_non_disease", "predicted_disease"],
        ).to_csv(output_dir / f"confusion_matrix_{safe_name(model_name)}.csv")

    cv_results = pd.DataFrame(cv_rows)
    test_results = pd.DataFrame(test_rows)
    comparison = cv_results.merge(test_results, on="model", suffixes=("_cv", "_test"))
    comparison = comparison.sort_values(
        ["f1_mean", "accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)

    best_name = str(comparison.loc[0, "model"])
    best_model = fitted_models[best_name]
    importance_count = min(5000, len(x_test))
    if importance_count < len(x_test):
        x_importance, _, y_importance, _ = train_test_split(
            x_test,
            y_test,
            train_size=importance_count,
            random_state=seed,
            stratify=y_test,
        )
    else:
        x_importance, y_importance = x_test, y_test
    print(f"Estimating feature importance for {best_name}...")
    importance = permutation_importance(
        best_model,
        x_importance,
        y_importance,
        scoring="f1",
        n_repeats=3,
        random_state=seed,
        n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean_f1_decrease": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean_f1_decrease", ascending=False)
    importance_frame.to_csv(output_dir / "feature_importance.csv", index=False)

    joblib.dump(
        {"model": best_model, "feature_columns": FEATURE_COLUMNS, "positive_class": 1},
        output_dir / "best_model.joblib",
    )
    best_test = test_results.loc[test_results["model"] == best_name].iloc[0]
    summary_lines = [
        "Cardiovascular disease classification experiment",
        f"Selected model (highest mean cross-validation F1): {best_name}",
        f"Cross-validation: stratified {cv_folds}-fold on {sample_count:,} training rows",
        f"Holdout test rows: {len(x_test):,}",
        f"Holdout accuracy: {best_test['accuracy']:.4f}",
        f"Holdout precision: {best_test['precision']:.4f}",
        f"Holdout recall: {best_test['recall']:.4f}",
        f"Holdout F1-score: {best_test['f1']:.4f}",
        "",
        "Data cleaning:",
        *[f"  {key}: {value:,}" for key, value in cleaning.items()],
        "",
        "This educational model is not a medical diagnosis or clinical decision tool.",
        "Predictions require validation by qualified healthcare professionals.",
    ]
    (output_dir / "run_summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    print(f"Best model by cross-validation F1: {best_name}")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Results saved in: {output_dir.resolve()}")
    return comparison


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=project_dir / "data" / "cardio_train.csv",
        help="Path to the semicolon-separated cardio_train.csv dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "results",
        help="Directory for metrics, model, and feature-importance outputs.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--cv-samples",
        type=int,
        default=10_000,
        help="Maximum training records used for cross-validation to keep KNN practical.",
    )
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset file not found: {args.data}")
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2.")
    if args.cv_samples < args.cv_folds:
        parser.error("--cv-samples must be at least --cv-folds.")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1.")
    return args


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    run_experiment(
        data_path=args.data,
        output_dir=args.output,
        seed=args.seed,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        cv_samples=args.cv_samples,
    )
    print(f"Total runtime: {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
