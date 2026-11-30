import sqlite3
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports" / "figures"

# 1. Load ML Artifacts
print("[+] Loading ML Champion Model & Feature Metadata...")
model = joblib.load(MODELS_DIR / "champion_model.joblib")
feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
df_summary = pd.read_parquet(DATA_DIR / "processed_collision_dataset.parquet", engine="fastparquet")

# 2. Database Connection Helper
def get_db_connection():
    conn = sqlite3.connect(DATA_DIR / "road_safety.db")
    conn.row_factory = sqlite3.Row
    return conn

# -------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------
@app.route('/')
def serve_index():
    return send_from_directory('static', 'index.html')

@app.route('/api/stats', methods=['GET'])
def get_stats():
    # Fetch directly from SQLite DB
    conn = get_db_connection()
    total = conn.execute("SELECT COUNT(*) FROM collisions").fetchone()[0]
    fatal_serious = conn.execute("SELECT COUNT(*) FROM collisions WHERE binary_high_risk = 1").fetchone()[0]
    conn.close()
    
    slight = total - fatal_serious
    
    # Read actual benchmark CSV generated from training
    bench_csv = MODELS_DIR / "benchmark_summary.csv"
    if bench_csv.exists():
        df_bench = pd.read_csv(bench_csv)
        # Rename first column if unnamed
        if 'Unnamed: 0' in df_bench.columns:
            df_bench.rename(columns={'Unnamed: 0': 'Model'}, inplace=True)
        elif df_bench.columns[0] != 'Model':
            df_bench.rename(columns={df_bench.columns[0]: 'Model'}, inplace=True)
        benchmarks_data = df_bench.to_dict(orient='records')
    else:
        benchmarks_data = []

    return jsonify({
        "total_records": total,
        "slight_accidents": slight,
        "fatal_serious_accidents": fatal_serious,
        "high_risk_ratio": round((fatal_serious / total) * 100, 2),
        "benchmarks": benchmarks_data
    })

@app.route('/api/map-points', methods=['GET'])
def get_map_points():
    # Return 1,200 high-risk points for fluid map rendering
    sample = df_summary[df_summary['binary_high_risk'] == 1].sample(n=1200, random_state=42)
    points = sample[['latitude', 'longitude', 'speed_limit', 'number_of_vehicles', 'number_of_casualties']].to_dict(orient='records')
    return jsonify(points)

@app.route('/api/predict', methods=['POST'])
def predict_risk():
    data = request.json
    
    speed_limit = float(data.get('speed_limit', 30))
    road_type = int(data.get('road_type', 6))
    road_surface = int(data.get('road_surface_conditions', 1))
    weather = int(data.get('weather_conditions', 1))
    light = int(data.get('light_conditions', 1))
    urban_rural = int(data.get('urban_or_rural_area', 1))
    num_vehicles = int(data.get('number_of_vehicles', 2))
    num_casualties = int(data.get('number_of_casualties', 1))
    has_moto = int(data.get('has_motorcycle', 0))
    has_heavy = int(data.get('has_hgv', 0))
    has_ped = int(data.get('has_pedestrian', 0))
    driver_age = float(data.get('mean_driver_age', 35))
    crash_hour = int(data.get('hour', 18))

    input_dict = {
        'latitude': 52.4862,
        'longitude': -1.8904,
        'speed_limit': speed_limit,
        'road_type': road_type,
        'road_surface_conditions': road_surface,
        'weather_conditions': weather,
        'light_conditions': light,
        'junction_detail': 0,
        'junction_control': 4,
        'urban_or_rural_area': urban_rural,
        'number_of_vehicles': num_vehicles,
        'number_of_casualties': num_casualties,
        'has_motorcycle': has_moto,
        'has_hgv': has_heavy,
        'has_pedestrian': has_ped,
        'mean_driver_age': driver_age,
        'hour': crash_hour,
        'hour_sin': np.sin(2 * np.pi * crash_hour / 24.0),
        'hour_cos': np.cos(2 * np.pi * crash_hour / 24.0),
        'day_sin': np.sin(2 * np.pi * 3 / 7.0),
        'day_cos': np.cos(2 * np.pi * 3 / 7.0),
        'is_weekend': 0
    }
    
    input_df = pd.DataFrame([input_dict])[feature_names]
    prob = float(model.predict_proba(input_df)[0][1])
    is_high_risk = bool(prob >= 0.50)

    # Simplified localized attribution factors for frontend display
    factors = []
    if has_moto: factors.append({"factor": "Motorcycle Involved", "impact": "+25% Risk (Vulnerable)", "type": "danger"})
    if has_ped: factors.append({"factor": "Pedestrian In Roadway", "impact": "+12% Severity Elev.", "type": "danger"})
    if speed_limit >= 60: factors.append({"factor": f"High Speed Limit ({int(speed_limit)}mph)", "impact": "+8% Kinetic Risk", "type": "danger"})
    if light in [5, 6]: factors.append({"factor": "Darkness / Poor Illumination", "impact": "+6% Perceptual Delay", "type": "warning"})
    if not factors: factors.append({"factor": "Standard Urban Corridor", "impact": "Baseline Conditions", "type": "success"})

    return jsonify({
        "risk_probability": round(prob * 100, 2),
        "is_high_risk": is_high_risk,
        "classification": "FATAL / SERIOUS RISK" if is_high_risk else "SLIGHT RISK",
        "local_factors": factors
    })

# Serve thesis figures directly to web dashboard
@app.route('/figures/<filename>')
def serve_figure(filename):
    return send_from_directory(REPORTS_DIR, filename)

if __name__ == '__main__':
    print("[+] Starting UK Road Safety Web Application on http://localhost:5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=False)