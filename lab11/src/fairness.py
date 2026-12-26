
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "lab11" / "results" / "fairness"

RANDOM_STATE = 42
SENSITIVE_COLUMNS = ["sex", "race"]


def load_adult_dataset():
    print("Downloading Adult Census Income dataset...")

    adult = fetch_openml(
        name="adult",
        version=2,
        as_frame=True,
    )

    data = adult.data.copy()
    target = adult.target.astype(str).str.strip()

    # Remove rows containing missing-value markers.
    data = data.replace("?", np.nan)
    data = data.replace(" ?", np.nan)

    combined = data.copy()
    combined["income"] = target

    combined = combined.dropna()

    # Convert income labels into binary values.
    combined["income"] = (
        combined["income"]
        .str.replace(".", "", regex=False)
        .str.strip()
    )

    combined = combined[
        combined["income"].isin(["<=50K", ">50K"])
    ]

    y = (combined["income"] == ">50K").astype(int)

    # Keep sensitive attributes separate from prediction features.
    sensitive = combined[SENSITIVE_COLUMNS].copy()

    X = combined.drop(
        columns=["income", "sex", "race"]
    )

    print(f"Usable rows: {len(X)}")
    print(f"Prediction features: {list(X.columns)}")
    print("Sensitive attributes excluded from model inputs: sex, race")

    return X, y, sensitive


def build_model(X):
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    return model


def calculate_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    positive_rate = np.mean(y_pred == 1)
    tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan

    return {
        "count": len(y_true),
        "accuracy": accuracy,
        "positive_rate": positive_rate,
        "tpr": tpr,
        "fpr": fpr,
    }


def evaluate_groups(y_true, y_pred, sensitive, model_name):
    rows = []

    for attribute in SENSITIVE_COLUMNS:
        groups = sensitive[attribute].astype(str)

        for group in sorted(groups.unique()):
            mask = groups.to_numpy() == group

            metrics = calculate_metrics(
                np.asarray(y_true)[mask],
                np.asarray(y_pred)[mask],
            )

            rows.append({
                "model": model_name,
                "attribute": attribute,
                "group": group,
                **metrics,
            })

    return rows


def calculate_fairness_differences(rows, model_name):
    summaries = []

    for attribute in SENSITIVE_COLUMNS:
        selected = [
            row for row in rows
            if row["model"] == model_name
            and row["attribute"] == attribute
        ]

        positive_rates = [
            row["positive_rate"] for row in selected
        ]

        tprs = [
            row["tpr"] for row in selected
            if not np.isnan(row["tpr"])
        ]

        fprs = [
            row["fpr"] for row in selected
            if not np.isnan(row["fpr"])
        ]

        dp_difference = (
            max(positive_rates) - min(positive_rates)
        )

        tpr_difference = (
            max(tprs) - min(tprs) if tprs else np.nan
        )

        fpr_difference = (
            max(fprs) - min(fprs) if fprs else np.nan
        )

        eo_difference = max(
            tpr_difference,
            fpr_difference,
        )

        summaries.append({
            "model": model_name,
            "attribute": attribute,
            "demographic_parity_difference": dp_difference,
            "tpr_difference": tpr_difference,
            "fpr_difference": fpr_difference,
            "equalized_odds_difference": eo_difference,
        })

    return summaries


def calculate_reweighting(sensitive_train, y_train):
    """
    Give equal total training weight to each
    sex/race/income combination.
    """

    strata = (
        sensitive_train["sex"].astype(str)
        + "|"
        + sensitive_train["race"].astype(str)
        + "|"
        + y_train.astype(str)
    )

    counts = strata.value_counts()

    number_of_strata = len(counts)
    total_rows = len(strata)

    weights = strata.map(
        lambda value: total_rows / (
            number_of_strata * counts[value]
        )
    )

    return weights.to_numpy(dtype=float)


def save_csv(rows, filename):
    if not rows:
        return

    path = RESULTS_DIR / filename

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, sensitive = load_adult_dataset()

    X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = (
        train_test_split(
            X,
            y,
            sensitive,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    print("\nTraining baseline model...")
    baseline_model = build_model(X_train)
    baseline_model.fit(X_train, y_train)

    baseline_predictions = baseline_model.predict(X_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions,
    )

    print(f"Baseline overall accuracy: {baseline_accuracy:.4f}")

    baseline_rows = evaluate_groups(
        y_test,
        baseline_predictions,
        sensitive_test,
        "baseline",
    )

    print("\nTraining reweighted model...")
    reweighted_model = build_model(X_train)

    sample_weights = calculate_reweighting(
        sensitive_train,
        y_train,
    )

    reweighted_model.fit(
        X_train,
        y_train,
        classifier__sample_weight=sample_weights,
    )

    reweighted_predictions = reweighted_model.predict(X_test)

    reweighted_accuracy = accuracy_score(
        y_test,
        reweighted_predictions,
    )

    print(
        f"Reweighted overall accuracy: "
        f"{reweighted_accuracy:.4f}"
    )

    reweighted_rows = evaluate_groups(
        y_test,
        reweighted_predictions,
        sensitive_test,
        "reweighted",
    )

    all_rows = baseline_rows + reweighted_rows

    fairness_summaries = (
        calculate_fairness_differences(
            all_rows,
            "baseline",
        )
        + calculate_fairness_differences(
            all_rows,
            "reweighted",
        )
    )

    print("\nGroup-level results:")
    for row in all_rows:
        print(
            f"{row['model']:10} | "
            f"{row['attribute']:5} | "
            f"{row['group']:20} | "
            f"Accuracy: {row['accuracy']:.3f} | "
            f"Positive rate: {row['positive_rate']:.3f} | "
            f"TPR: {row['tpr']:.3f} | "
            f"FPR: {row['fpr']:.3f}"
        )

    print("\nFairness differences:")
    for summary in fairness_summaries:
        print(
            f"{summary['model']:10} | "
            f"{summary['attribute']:5} | "
            f"Demographic parity difference: "
            f"{summary['demographic_parity_difference']:.4f} | "
            f"Equalized odds difference: "
            f"{summary['equalized_odds_difference']:.4f}"
        )

    save_csv(all_rows, "group_metrics.csv")
    save_csv(fairness_summaries, "fairness_differences.csv")

    print("\nFairness experiments completed!")


if __name__ == "__main__":
    main()
