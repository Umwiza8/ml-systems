
import os
import sys
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from custom_transformers import TrainingPercentileClipper


# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Load processed training and test data
X_train = pd.read_csv(os.path.join(RESULTS_DIR, "X_train_clean.csv"))
X_test = pd.read_csv(os.path.join(RESULTS_DIR, "X_test_raw.csv"))

y_train = pd.read_csv(os.path.join(RESULTS_DIR, "y_train_clean.csv")).squeeze()
y_test = pd.read_csv(os.path.join(RESULTS_DIR, "y_test.csv")).squeeze()


# Feature engineering
def add_features(data):
    data = data.copy()

    if "capital-gain" in data.columns and "capital-loss" in data.columns:
        data["capital_net"] = data["capital-gain"] - data["capital-loss"]

    if "hours-per-week" in data.columns and "age" in data.columns:
        data["hours_per_age"] = (
            data["hours-per-week"] / data["age"].replace(0, 1)
        )

    return data


# Model training and evaluation
def train_and_evaluate(X_train, X_test, y_train, y_test, use_engineered_features):
    if use_engineered_features:
        X_train = add_features(X_train)
        X_test = add_features(X_test)

    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", TrainingPercentileClipper()),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions, pos_label=">50K")),
        "precision": float(precision_score(y_test, predictions, pos_label=">50K")),
        "recall": float(recall_score(y_test, predictions, pos_label=">50K"))
    }

    return model, metrics


# Train and compare both versions
results = []

for use_features in [False, True]:
    name = "With engineered features" if use_features else "Without engineered features"

    print(f"\nTraining model: {name}")

    model, metrics = train_and_evaluate(
        X_train,
        X_test,
        y_train,
        y_test,
        use_features
    )

    results.append({
        "model": name,
        **metrics
    })

    print(metrics)

    if use_features:
        best_model = model
        best_metrics = metrics


# Save model comparison
comparison_df = pd.DataFrame(results)
comparison_df.to_csv(
    os.path.join(RESULTS_DIR, "model_comparison.csv"),
    index=False
)


# Save the best baseline model
model_path = os.path.join(MODELS_DIR, "baseline_model.joblib")
joblib.dump(best_model, model_path)

print(f"\nBASELINE MODEL SAVED: {model_path}")


# Save metrics
metrics_data = {
    "model": "Logistic Regression",
    "dataset": "Adult Census Income",
    "features": "With engineered features",
    "target": "Income above $50K",
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    **best_metrics
}

metrics_path = os.path.join(RESULTS_DIR, "metrics.json")

with open(metrics_path, "w") as file:
    json.dump(metrics_data, file, indent=4)

print(f"METRICS SAVED: {metrics_path}")
