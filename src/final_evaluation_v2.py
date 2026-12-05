
"""Final held-out test evaluation for selected CatBoost V2."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay,
)

from src.feature_config import FEATURE_COLUMNS, TARGET_COLUMN


BASE = Path("models/v2")
DATA = Path("data/splits_v2")
FIGURES = Path("reports/figures/v2")

FIGURES.mkdir(parents=True, exist_ok=True)


def main():
    with open(BASE / "champion_selection.json") as f:
        selection = json.load(f)

    threshold = float(selection["threshold"])

    bundle = joblib.load(
        BASE / "catboost_baseline_bundle.joblib"
    )

    model = bundle["model"]

    df = pd.read_parquet(DATA / "test.parquet")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].to_numpy()

    X[bundle["numeric_columns"]] = (
        bundle["numeric_imputer"].transform(
            X[bundle["numeric_columns"]]
        )
    )

    X[bundle["categorical_columns"]] = (
        bundle["categorical_imputer"].transform(
            X[bundle["categorical_columns"]]
        )
    )

    for col in bundle["categorical_columns"]:
        X[col] = X[col].astype("int64").astype(str)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": "CatBoost Cost-Sensitive V2",
        "dataset": "Held-out Test",
        "test_records": int(len(y)),
        "threshold": threshold,
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "macro_f1": float(
            f1_score(y, predictions, average="macro")
        ),
        "mcc": float(
            matthews_corrcoef(y, predictions)
        ),
        "high_risk_precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "high_risk_recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions
        ).tolist(),
    }

    with open(
        BASE / "final_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(
        y,
        predictions,
        target_names=["Slight", "Fatal/Serious"],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).T.to_csv(
        FIGURES / "test_classification_report.csv"
    )

    # Figure 1: Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y,
        predictions,
        display_labels=["Slight", "Fatal/Serious"],
        cmap="Blues",
        values_format="d",
    )
    plt.title("CatBoost V2 — Held-Out Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        FIGURES / "figure1_confusion_matrix.png",
        dpi=300,
    )
    plt.close()

    # Figure 2: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(
        y, probabilities
    )

    plt.figure(figsize=(8, 6))
    plt.plot(
        recall,
        precision,
        label=f"CatBoost AP = {metrics['average_precision']:.4f}",
    )
    plt.axhline(
        y.mean(),
        linestyle="--",
        color="gray",
        label="Class prevalence baseline",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Held-Out Test Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES / "figure2_pr_curve.png",
        dpi=300,
    )
    plt.close()

    # Figure 3: ROC Curve
    fpr, tpr, _ = roc_curve(y, probabilities)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {metrics['roc_auc']:.4f}",
    )
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Held-Out Test ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES / "figure3_roc_curve.png",
        dpi=300,
    )
    plt.close()

    print("\n=== FINAL HELD-OUT TEST RESULTS ===")
    print(json.dumps(metrics, indent=2))
    print("\n[PASS] Final evaluation and figures generated.")


if __name__ == "__main__":
    main()
