
"""Flask API V2 for UK Road Safety Severity Analytics."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import Pool
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from app.analytics import build_analytics
from app.insights import create_insights_blueprint

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
MODELS = BASE / "models" / "v2"
FIGURES = BASE / "reports" / "figures" / "v2"

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

bundle = joblib.load(
    MODELS / "catboost_baseline_bundle.joblib"
)
model = bundle["model"]

with open(MODELS / "champion_selection.json") as f:
    selection = json.load(f)

with open(MODELS / "final_test_metrics.json") as f:
    test_metrics = json.load(f)

threshold = float(selection["threshold"])

df = pd.read_parquet(
    DATA / "processed_collision_dataset_v2.parquet"
)

app.register_blueprint(create_insights_blueprint(df))

feature_columns = bundle["feature_columns"]
numeric_columns = bundle["numeric_columns"]
categorical_columns = bundle["categorical_columns"]


def prepare_features(frame):
    X = frame[feature_columns].copy()

    X[numeric_columns] = bundle[
        "numeric_imputer"
    ].transform(X[numeric_columns])

    X[categorical_columns] = bundle[
        "categorical_imputer"
    ].transform(X[categorical_columns])

    for col in categorical_columns:
        X[col] = X[col].astype("int64").astype(str)

    return X


@app.route("/")
def index():
    return send_from_directory(
        app.static_folder, "index.html"
    )


@app.route("/api/stats")
def stats():
    total = len(df)
    high_risk = int(df["binary_high_risk"].sum())

    leaderboard = pd.read_csv(
        MODELS / "full_validation_leaderboard.csv"
    )

    return jsonify({
        "total_records": total,
        "slight_accidents": total - high_risk,
        "fatal_serious_accidents": high_risk,
        "high_risk_ratio": round(
            high_risk / total * 100, 2
        ),
        "champion": "CatBoost Cost-Sensitive V2",
        "test_metrics": test_metrics,
        "benchmarks": leaderboard.fillna("").to_dict(
            orient="records"
        ),
    })

@app.route("/api/analytics")
def analytics():
    return jsonify(build_analytics(df))


@app.route("/api/map-points")
def map_points():
    high_risk = df[
        df["binary_high_risk"] == 1
    ]

    sample = high_risk.sample(
        n=min(1200, len(high_risk)),
        random_state=42,
    )

    return jsonify(
        sample[
            [
                "latitude",
                "longitude",
                "speed_limit",
                "number_of_vehicles",
                "number_of_casualties",
            ]
        ].to_dict(orient="records")
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({
            "error": "Expected a JSON object."
        }), 400

    defaults = {
        "latitude": 52.4862,
        "longitude": -1.8904,
        "speed_limit": 30,
        "road_type": 6,
        "road_surface_conditions": 1,
        "weather_conditions": 1,
        "light_conditions": 1,
        "junction_detail": 0,
        "junction_control": -1,
        "urban_or_rural_area": 1,
        "number_of_vehicles": 2,
        "number_of_casualties": 1,
        "has_motorcycle": 0,
        "has_hgv": 0,
        "has_pedestrian": 0,
        "mean_driver_age": 35,
        "hour": 18,
        "is_weekend": 0,
    }

    row = defaults.copy()
    row.update({
        key: value
        for key, value in payload.items()
        if key in defaults
    })

    try:
        hour = int(row["hour"])

        if not 0 <= hour <= 23:
            raise ValueError("hour must be between 0 and 23")

        for key in ["latitude", "longitude", "mean_driver_age"]:
            row[key] = float(row[key])

        if not -90 <= row["latitude"] <= 90:
            raise ValueError("Invalid latitude")

        if not -180 <= row["longitude"] <= 180:
            raise ValueError("Invalid longitude")

        for key in [
            "speed_limit",
            "road_type",
            "road_surface_conditions",
            "weather_conditions",
            "light_conditions",
            "junction_detail",
            "junction_control",
            "urban_or_rural_area",
            "number_of_vehicles",
            "number_of_casualties",
            "has_motorcycle",
            "has_hgv",
            "has_pedestrian",
            "is_weekend",
        ]:
            row[key] = int(row[key])

        if row["number_of_vehicles"] < 1:
            raise ValueError("number_of_vehicles must be >= 1")

        if row["number_of_casualties"] < 1:
            raise ValueError("number_of_casualties must be >= 1")

        row["hour_sin"] = np.sin(
            2 * np.pi * hour / 24
        )
        row["hour_cos"] = np.cos(
            2 * np.pi * hour / 24
        )

        # Fixed demonstration weekday (STATS19 code 3).
        day = 3
        row["day_sin"] = np.sin(
            2 * np.pi * day / 7
        )
        row["day_cos"] = np.cos(
            2 * np.pi * day / 7
        )

        frame = pd.DataFrame([row])

        # Preserve missing-category convention.
        for col in categorical_columns:
            if col in frame.columns:
                frame[col] = frame[col].replace(
                    -1, np.nan
                )

        X = prepare_features(frame)

        pool = Pool(
            X,
            cat_features=categorical_columns,
        )

        probability = float(
            model.predict_proba(pool)[0, 1]
        )

        shap_values = model.get_feature_importance(
            pool,
            type="ShapValues",
        )[0]

        contributions = shap_values[:-1]

        ranked = sorted(
            zip(feature_columns, contributions),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:5]

        factors = []

        for feature, contribution in ranked:
            factors.append({
                "factor": feature.replace("_", " ").title(),
                "impact": (
                    f"{contribution:+.3f} log-odds"
                ),
                "type": (
                    "danger"
                    if contribution > 0
                    else "protective"
                ),
            })

        return jsonify({
            "risk_probability": round(
                probability * 100, 2
            ),
            "is_high_risk": bool(
                probability >= threshold
            ),
            "classification": (
                "FATAL / SERIOUS SEVERITY"
                if probability >= threshold
                else "SLIGHT SEVERITY"
            ),
            "decision_threshold": threshold,
            "local_factors": factors,
            "explanation_scale": "log-odds",
            "model": "CatBoost Cost-Sensitive V2",
        })

    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({
            "error": str(exc)
        }), 400


@app.route("/figures/<path:filename>")
def figures(filename):
    return send_from_directory(
        FIGURES, filename
    )


if __name__ == "__main__":
    print("[+] Starting UK Road Safety API V2...")
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
    )
