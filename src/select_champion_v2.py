
"""Select CatBoost decision threshold using validation data only."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

from src.feature_config import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

BASE = Path("models/v2")
DATA = Path("data/splits_v2")

bundle = joblib.load(BASE / "catboost_baseline_bundle.joblib")

model = bundle["model"]
numeric_imputer = bundle["numeric_imputer"]
categorical_imputer = bundle["categorical_imputer"]

numeric_columns = bundle["numeric_columns"]
categorical_columns = bundle["categorical_columns"]

df = pd.read_parquet(DATA / "validation.parquet")

X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].to_numpy()

X[numeric_columns] = numeric_imputer.transform(
    X[numeric_columns]
)

X[categorical_columns] = categorical_imputer.transform(
    X[categorical_columns]
)

for col in categorical_columns:
    X[col] = X[col].astype("int64").astype(str)

probabilities = model.predict_proba(X)[:, 1]

results = []

for threshold in np.arange(0.10, 0.91, 0.01):
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": round(float(threshold), 2),
        "macro_f1": f1_score(y, predictions, average="macro"),
        "mcc": matthews_corrcoef(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
    })

results_df = pd.DataFrame(results)

best = results_df.sort_values(
    ["macro_f1", "mcc"],
    ascending=False,
).iloc[0]

results_df.to_csv(
    BASE / "threshold_analysis.csv",
    index=False,
)

selection = {
    "model": "CatBoost Cost-Sensitive",
    "selection_basis": "Operational balance and validation Macro F1",
    "threshold": float(best["threshold"]),
    "validation_macro_f1": float(best["macro_f1"]),
    "validation_mcc": float(best["mcc"]),
    "validation_precision": float(best["precision"]),
    "validation_recall": float(best["recall"]),
}

with open(
    BASE / "champion_selection.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(selection, f, indent=2)

print("\n=== SELECTED CHAMPION ===")
print(json.dumps(selection, indent=2))
print("\n[PASS] Validation threshold selection completed.")
