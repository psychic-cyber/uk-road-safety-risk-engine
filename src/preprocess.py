import pandas as pd
import numpy as np
from pathlib import Path
import joblib

data_dir = Path("data")

print("=" * 65)
print("[+] Loading Raw Datasets...")
col_path = data_dir / "dft-road-casualty-statistics-collision-2025.csv"
veh_path = data_dir / "dft-road-casualty-statistics-vehicle-2025.csv"
cas_path = data_dir / "dft-road-casualty-statistics-casualty-2025.csv"

df_col = pd.read_csv(col_path, low_memory=False)
df_veh = pd.read_csv(veh_path, low_memory=False)
df_cas = pd.read_csv(cas_path, low_memory=False)

print(f"Loaded: Collision={df_col.shape}, Vehicle={df_veh.shape}, Casualty={df_cas.shape}")

# ---------------------------------------------------------
# 1. VEHICLE LEVEL AGGREGATIONS
# ---------------------------------------------------------
print("\n[+] Aggregating Vehicle Features per Collision...")
veh_agg = df_veh.groupby('collision_index').agg(
    total_vehicles=('vehicle_reference', 'count'),
    mean_driver_age=('age_of_driver', lambda x: x[x > 0].mean() if len(x[x > 0]) > 0 else np.nan),
    has_motorcycle=('vehicle_type', lambda x: int(any(v in [2, 3, 4, 5, 23, 97] for v in x))),
    has_hgv=('vehicle_type', lambda x: int(any(v in [19, 20, 21, 98] for v in x))),
    left_hand_drive=('generic_make_model', 'count') # placeholder aggregation
).reset_index()

# ---------------------------------------------------------
# 2. CASUALTY LEVEL AGGREGATIONS
# ---------------------------------------------------------
print("[+] Aggregating Casualty Features per Collision...")
cas_agg = df_cas.groupby('collision_index').agg(
    total_casualties=('casualty_reference', 'count'),
    has_pedestrian=('casualty_class', lambda x: int(any(c == 3 for c in x))),
    pedestrian_fatal_or_serious=('casualty_severity', lambda x: int(any(s in [1, 2] for s in x)))
).reset_index()

# ---------------------------------------------------------
# 3. MERGE ON collision_index
# ---------------------------------------------------------
print("[+] Merging into Master Analytical Dataset...")
master = df_col.merge(veh_agg, on='collision_index', how='left')
master = master.merge(cas_agg, on='collision_index', how='left')

# ---------------------------------------------------------
# 4. CLEANING & FILTERING
# ---------------------------------------------------------
# Drop records without coordinates
master = master.dropna(subset=['latitude', 'longitude']).copy()

# Target definition:
# 1 = Fatal, 2 = Serious, 3 = Slight
# Binary Risk: 1 (Fatal/Serious - High Risk), 0 (Slight - Low Risk)
# Multi-class target: 0: Slight, 1: Serious, 2: Fatal
master['target_severity'] = master['collision_severity'].map({3: 0, 2: 1, 1: 2})
master['binary_high_risk'] = master['collision_severity'].apply(lambda x: 1 if x in [1, 2] else 0)

# ---------------------------------------------------------
# 5. TEMPORAL & CYCLICAL FEATURE ENGINEERING
# ---------------------------------------------------------
print("[+] Engineering Cyclical & Temporal Features...")
if 'time' in master.columns:
    # Extract hour
    master['hour'] = pd.to_datetime(master['time'], format='%H:%M', errors='coerce').dt.hour.fillna(12)
else:
    master['hour'] = 12

# Cyclical 24-hour sin/cos
master['hour_sin'] = np.sin(2 * np.pi * master['hour'] / 24.0)
master['hour_cos'] = np.cos(2 * np.pi * master['hour'] / 24.0)

# Day of week (1=Sunday, 7=Saturday standard stats19)
master['day_of_week'] = master['day_of_week'].fillna(4)
master['day_sin'] = np.sin(2 * np.pi * master['day_of_week'] / 7.0)
master['day_cos'] = np.cos(2 * np.pi * master['day_of_week'] / 7.0)

# Weekend Flag
master['is_weekend'] = master['day_of_week'].isin([1, 7]).astype(int)

# ---------------------------------------------------------
# 6. SELECT HIGH-VALUE ANALYTICAL FEATURES
# ---------------------------------------------------------
feature_cols = [
    # Coordinates
    'latitude', 'longitude',
    
    # Road Context
    'speed_limit', 'road_type', 'road_surface_conditions',
    'weather_conditions', 'light_conditions', 'junction_detail',
    'junction_control', 'urban_or_rural_area',
    
    # Vehicle & Incident Dynamics
    'number_of_vehicles', 'number_of_casualties',
    'has_motorcycle', 'has_hgv', 'has_pedestrian', 'mean_driver_age',
    
    # Temporal
    'hour', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend',
    
    # Targets
    'target_severity', 'binary_high_risk'
]

# Keep existing columns only
available_cols = [c for c in feature_cols if c in master.columns]
final_df = master[available_cols].copy()

# Impute negative (-1 means missing/unrecorded in stats19)
for col in final_df.select_dtypes(include=[np.number]).columns:
    if col not in ['target_severity', 'binary_high_risk', 'latitude', 'longitude']:
        final_df[col] = final_df[col].apply(lambda x: np.nan if x == -1 else x)
        final_df[col] = final_df[col].fillna(final_df[col].median())

print(f"\n[+] Final Processed Dataset Shape: {final_df.shape}")
print(f"[+] Total Non-Null Rows: {len(final_df)}")

# Save to parquet (efficient compression) and sample CSV
output_parquet = data_dir / "processed_collision_dataset.parquet"
output_csv = data_dir / "processed_collision_dataset_sample.csv"

final_df.to_parquet(output_parquet, index=False)
final_df.head(5000).to_csv(output_csv, index=False)

print(f"[+] Saved Clean Dataset to: {output_parquet}")
print(f"[+] Saved Sample CSV to: {output_csv}")
print("=" * 65)
