
"""Generate TreeSHAP explanations for the frozen CatBoost V2 model."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catboost import Pool

from src.feature_config import FEATURE_COLUMNS

MODEL_DIR = Path("models/v2")
DATA_DIR = Path("data/splits_v2")
FIG_DIR = Path("reports/figures/v2")

FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_SIZE = 1000


def prepare_features(df, bundle):
    X = df[bundle["feature_columns"]].copy()

    numeric = bundle["numeric_columns"]
    categorical = bundle["categorical_columns"]

    X[numeric] = bundle["numeric_imputer"].transform(
        X[numeric]
    )

    X[categorical] = bundle["categorical_imputer"].transform(
        X[categorical]
    )

    for col in categorical:
        X[col] = X[col].astype("int64").astype(str)

    return X


def main():
    print("[+] Loading frozen CatBoost V2 model...")

    bundle = joblib.load(
        MODEL_DIR / "catboost_baseline_bundle.joblib"
    )

    model = bundle["model"]

    # Use training observations for global model interpretation.
    # Do not use the held-out test set for exploratory SHAP analysis.
    df = pd.read_parquet(DATA_DIR / "train.parquet")

    sample = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=SEED,
    )

    X = prepare_features(sample, bundle)

    pool = Pool(
        data=X,
        cat_features=bundle["categorical_columns"],
    )

    print("[+] Computing CatBoost TreeSHAP values...")

    # CatBoost native SHAP output:
    # one contribution per feature plus expected value.
    raw_shap = model.get_feature_importance(
        data=pool,
        type="ShapValues",
    )

    values = raw_shap[:, :-1]
    base_values = raw_shap[:, -1]

    assert values.shape == (
        len(X),
        len(FEATURE_COLUMNS),
    )

    # Verify SHAP additivity on the model's raw-score scale.
    raw_predictions = model.predict(
        pool,
        prediction_type="RawFormulaVal",
    )

    np.testing.assert_allclose(
        values.sum(axis=1) + base_values,
        np.asarray(raw_predictions).reshape(-1),
        rtol=1e-5,
        atol=1e-5,
    )

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_absolute_shap": np.abs(values).mean(axis=0),
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance.to_csv(
        MODEL_DIR / "shap_feature_importance_v2.csv",
        index=False,
    )

    # Convert categorical values to numeric codes only for
    # visualization; explanations remain tied to original features.
    display_X = X.copy()

    for col in bundle["categorical_columns"]:
        display_X[col] = pd.to_numeric(
            display_X[col],
            errors="coerce",
        )

    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=display_X.to_numpy(dtype=float),
        feature_names=FEATURE_COLUMNS,
    )

    # Figure 4 — SHAP Beeswarm
    plt.figure(figsize=(11, 8))
    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
    )
    plt.title(
        "CatBoost V2 — Global TreeSHAP Summary\n"
        "Training Sample (n=1,000)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "figure4_shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    # Figure 5 — Global SHAP Importance
    plt.figure(figsize=(10, 7))
    shap.plots.bar(
        explanation,
        max_display=15,
        show=False,
    )
    plt.title(
        "CatBoost V2 — Mean Absolute SHAP Importance",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "figure5_shap_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    print("\n=== TOP 10 SHAP FEATURES ===")
    print(importance.head(10).to_string(index=False))

    print("\n[PASS] SHAP additivity verified.")
    print("[PASS] Figures 4 and 5 generated.")
    print("[PASS] Global feature importance saved.")


if __name__ == "__main__":
    main()
