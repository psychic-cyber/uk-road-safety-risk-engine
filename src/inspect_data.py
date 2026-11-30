import pandas as pd
from pathlib import Path

data_dir = Path("data")

collision_path = data_dir / "dft-road-casualty-statistics-collision-2025.csv"
vehicle_path = data_dir / "dft-road-casualty-statistics-vehicle-2025.csv"
casualty_path = data_dir / "dft-road-casualty-statistics-casualty-2025.csv"

print("=" * 65)
print("[+] Reading Collision Records...")
df_col = pd.read_csv(collision_path, low_memory=False)
print(f"Collision Shape: {df_col.shape}")

print("\n[+] Reading Vehicle Records...")
df_veh = pd.read_csv(vehicle_path, low_memory=False)
print(f"Vehicle Shape: {df_veh.shape}")

print("\n[+] Reading Casualty Records...")
df_cas = pd.read_csv(casualty_path, low_memory=False)
print(f"Casualty Shape: {df_cas.shape}")

print("=" * 65)
print("[+] Target Variable Check (collision_severity / accident_severity):")
target_cols = [c for c in df_col.columns if 'severity' in c.lower()]
print(f"Identified Target Columns: {target_cols}")

for col in target_cols:
    print(f"\nBreakdown for '{col}':")
    counts = df_col[col].value_counts(dropna=False)
    pcts = df_col[col].value_counts(normalize=True, dropna=False) * 100
    summary = pd.DataFrame({'Total Count': counts, 'Percentage (%)': pcts.round(2)})
    print(summary)

print("=" * 65)
print("[+] Spatial & Coordinate Columns:")
coords = [c for c in df_col.columns if any(k in c.lower() for k in ['latitude', 'longitude', 'easting', 'northing'])]
print(coords)

print("\n[+] Shared Identifier Columns:")
common_id = set(df_col.columns).intersection(set(df_veh.columns)).intersection(set(df_cas.columns))
print(f"Common Merge Keys: {common_id}")
print("=" * 65)
