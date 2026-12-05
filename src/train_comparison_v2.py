
"""V2 validation benchmarking for Logistic Regression, XGBoost and LightGBM."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.feature_config import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
)

DATA_DIR = Path("data/splits_v2")
OUTPUT_DIR = Path("models/v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_split(name):
    df = pd.read_parquet(DATA_DIR / f"{name}.parquet")
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value=-999,
            keep_empty_features=True,
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])


def evaluate(name, model, X_val, y_val):
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "model": name,
        "average_precision": float(
            average_precision_score(y_val, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_val, probabilities)
        ),
        "macro_f1": float(
            f1_score(y_val, predictions, average="macro")
        ),
        "mcc": float(
            matthews_corrcoef(y_val, predictions)
        ),
        "high_risk_precision": float(
            precision_score(y_val, predictions, zero_division=0)
        ),
        "high_risk_recall": float(
            recall_score(y_val, predictions, zero_division=0)
        ),
    }


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    weight = negative / positive

    estimators = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=SEED,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            scale_pos_weight=weight,
            random_state=SEED,
            n_jobs=4,
            verbose=-1,
        ),
    }

    results = []

    for name, estimator in estimators.items():
        print(f"\n[+] Training {name}...", flush=True)

        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", estimator),
        ])

        pipeline.fit(X_train, y_train)

        metrics = evaluate(name, pipeline, X_val, y_val)
        results.append(metrics)

        filename = name.lower().replace(" ", "_")
        joblib.dump(
            pipeline,
            OUTPUT_DIR / f"{filename}_pipeline.joblib",
        )

        print(json.dumps(metrics, indent=2), flush=True)

    summary = pd.DataFrame(results).sort_values(
        "average_precision",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "comparison_validation.csv",
        index=False,
    )

    print("\n=== VALIDATION BENCHMARK SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n[PASS] Three model comparisons completed.")


if __name__ == "__main__":
    main()
