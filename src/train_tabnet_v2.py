
"""Leakage-safe TabNet training and validation."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch

from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].to_numpy()


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="constant",
                    fill_value=-999,
                    keep_empty_features=True,
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )),
            ]),
            CATEGORICAL_COLUMNS,
        ),
    ])

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_val_encoded = preprocessor.transform(X_val)

    X_train_encoded = np.asarray(
        X_train_encoded, dtype=np.float32
    )
    X_val_encoded = np.asarray(
        X_val_encoded, dtype=np.float32
    )

    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 0.02},
        mask_type="sparsemax",
        seed=SEED,
        verbose=0,
        device_name="cpu",
    )

    print("[+] Training TabNet V2...", flush=True)

    model.fit(
        X_train=X_train_encoded,
        y_train=y_train,
        eval_set=[(X_val_encoded, y_val)],
        eval_name=["validation"],
        eval_metric=["auc"],
        max_epochs=30,
        patience=7,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
    )

    probabilities = model.predict_proba(X_val_encoded)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "model": "TabNet",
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

    joblib.dump(
        preprocessor,
        OUTPUT_DIR / "tabnet_preprocessor.joblib",
    )

    model.save_model(
        str(OUTPUT_DIR / "tabnet_model")
    )

    with open(
        OUTPUT_DIR / "tabnet_validation.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=2)

    print("\n=== TABNET VALIDATION RESULTS ===")
    print(json.dumps(metrics, indent=2))
    print("\n[PASS] TabNet V2 training completed.")


if __name__ == "__main__":
    main()
