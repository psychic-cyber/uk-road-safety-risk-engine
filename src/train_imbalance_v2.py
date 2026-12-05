
"""Compare unweighted and SMOTENC CatBoost against weighted baseline."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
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
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()


def prepare_data(X_train, X_val):
    numeric_imputer = SimpleImputer(strategy="median")
    categorical_imputer = SimpleImputer(
        strategy="constant",
        fill_value=-999,
        keep_empty_features=True,
    )

    X_train = X_train.copy()
    X_val = X_val.copy()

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

    return X_train, X_val, numeric_imputer, categorical_imputer


def as_catboost_input(X):
    X = X.copy()

    for col in CATEGORICAL_COLUMNS:
        X[col] = (
            pd.to_numeric(X[col], errors="raise")
            .round()
            .astype("int64")
            .astype(str)
        )

    return X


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

    X_train, X_val, num_imp, cat_imp = prepare_data(
        X_train, X_val
    )

    X_val_cb = as_catboost_input(X_val)

    results = []

    # Experiment B: Unweighted CatBoost
    print("[+] Training unweighted CatBoost...", flush=True)

    unweighted = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )

    unweighted.fit(
        as_catboost_input(X_train),
        y_train,
        cat_features=CATEGORICAL_COLUMNS,
    )

    results.append(
        evaluate("CatBoost Unweighted", unweighted, X_val_cb, y_val)
    )

    joblib.dump(
        {
            "model": unweighted,
            "numeric_imputer": num_imp,
            "categorical_imputer": cat_imp,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "numeric_columns": NUMERIC_COLUMNS,
        },
        OUTPUT_DIR / "catboost_unweighted_bundle.joblib",
    )

    # Experiment C: SMOTENC on training data only
    print("[+] Applying SMOTENC...", flush=True)

    categorical_indices = [
        FEATURE_COLUMNS.index(col)
        for col in CATEGORICAL_COLUMNS
    ]

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy=0.5,
        random_state=SEED,
        k_neighbors=5,
    )

    X_res, y_res = sampler.fit_resample(
        X_train[FEATURE_COLUMNS],
        y_train,
    )

    X_res = pd.DataFrame(
        X_res,
        columns=FEATURE_COLUMNS,
    )

    y_res = pd.Series(y_res)

    print("[+] Original distribution:")
    print(y_train.value_counts().sort_index())

    print("[+] Resampled distribution:")
    print(y_res.value_counts().sort_index())

    smote_model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )

    print("[+] Training SMOTENC CatBoost...", flush=True)

    smote_model.fit(
        as_catboost_input(X_res),
        y_res,
        cat_features=CATEGORICAL_COLUMNS,
    )

    results.append(
        evaluate("CatBoost SMOTENC", smote_model, X_val_cb, y_val)
    )

    joblib.dump(
        {
            "model": smote_model,
            "numeric_imputer": num_imp,
            "categorical_imputer": cat_imp,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "numeric_columns": NUMERIC_COLUMNS,
        },
        OUTPUT_DIR / "catboost_smotenc_bundle.joblib",
    )

    summary = pd.DataFrame(results)
    summary.to_csv(
        OUTPUT_DIR / "imbalance_validation.csv",
        index=False,
    )

    print("\n=== IMBALANCE EXPERIMENT RESULTS ===")
    print(summary.to_string(index=False))
    print("\n[PASS] Imbalance experiments completed.")


if __name__ == "__main__":
    main()
