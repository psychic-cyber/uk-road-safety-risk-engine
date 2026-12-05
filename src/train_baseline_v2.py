"""Leakage-safe CatBoost baseline with independent validation."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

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
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN]


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    # Fit imputers exclusively on training observations.
    numeric_imputer = SimpleImputer(strategy="median")
    categorical_imputer = SimpleImputer(
        strategy="constant",
        fill_value=-999,
        keep_empty_features=True,
    )

    X_train[NUMERIC_COLUMNS] = numeric_imputer.fit_transform(
        X_train[NUMERIC_COLUMNS]
    )
    X_val[NUMERIC_COLUMNS] = numeric_imputer.transform(
        X_val[NUMERIC_COLUMNS]
    )

    X_train[CATEGORICAL_COLUMNS] = categorical_imputer.fit_transform(
        X_train[CATEGORICAL_COLUMNS]
    )
    X_val[CATEGORICAL_COLUMNS] = categorical_imputer.transform(
        X_val[CATEGORICAL_COLUMNS]
    )

    # CatBoost categorical features must have consistent
    # string representations in training and inference.
    for col in CATEGORICAL_COLUMNS:
        X_train[col] = X_train[col].astype("int64").astype(str)
        X_val[col] = X_val[col].astype("int64").astype(str)

    weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        scale_pos_weight=float(weight),
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )

    print("[+] Training CatBoost baseline...")

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_COLUMNS,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False,
    )

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "model": "CatBoost Cost-Sensitive Baseline V2",
        "pr_auc_average_precision": float(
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
        "best_iteration": int(model.best_iteration_),
    }

    print("\n=== VALIDATION RESULTS ===")
    print(json.dumps(metrics, indent=2))

    joblib.dump(
        {
            "model": model,
            "numeric_imputer": numeric_imputer,
            "categorical_imputer": categorical_imputer,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "numeric_columns": NUMERIC_COLUMNS,
        },
        OUTPUT_DIR / "catboost_baseline_bundle.joblib",
    )

    with open(
        OUTPUT_DIR / "catboost_baseline_validation.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=2)

    print("\n[PASS] Baseline model and metrics saved.")


if __name__ == "__main__":
    main()