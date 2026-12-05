from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")


def main():
    print("[+] Loading STATS19 datasets...")

    collisions = pd.read_csv(
        DATA_DIR / "dft-road-casualty-statistics-collision-2025.csv",
        low_memory=False,
    )

    vehicles = pd.read_csv(
        DATA_DIR / "dft-road-casualty-statistics-vehicle-2025.csv",
        low_memory=False,
    )

    casualties = pd.read_csv(
        DATA_DIR / "dft-road-casualty-statistics-casualty-2025.csv",
        low_memory=False,
    )

    # Vehicle-level features
    vehicle_features = vehicles.groupby("collision_index").agg(
        has_motorcycle=(
            "vehicle_type",
            lambda x: int(x.isin([2, 3, 4, 5, 23, 97]).any()),
        ),
        has_hgv=(
            "vehicle_type",
            lambda x: int(x.isin([19, 20, 21, 98]).any()),
        ),
        mean_driver_age=(
            "age_of_driver",
            lambda x: x[x > 0].mean(),
        ),
    ).reset_index()

    # Casualty-level features
    casualty_features = casualties.groupby("collision_index").agg(
        has_pedestrian=(
            "casualty_class",
            lambda x: int((x == 3).any()),
        ),
    ).reset_index()

    # Merge datasets
    df = collisions.merge(
        vehicle_features,
        on="collision_index",
        how="left",
        validate="one_to_one",
    )

    df = df.merge(
        casualty_features,
        on="collision_index",
        how="left",
        validate="one_to_one",
    )

    # Preserve collision identity
    df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    # Binary target
    df["binary_high_risk"] = (
        df["collision_severity"].isin([1, 2]).astype(int)
    )

    df["target_severity"] = df["collision_severity"].map(
        {3: 0, 2: 1, 1: 2}
    )

    # Temporal features
    df["hour"] = pd.to_datetime(
        df["time"],
        format="%H:%M",
        errors="coerce",
    ).dt.hour

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["is_weekend"] = (
        df["day_of_week"].isin([1, 7]).astype(int)
    )

    feature_columns = [
        "collision_index",
        "latitude",
        "longitude",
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
        "mean_driver_age",
        "hour",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "is_weekend",
        "target_severity",
        "binary_high_risk",
    ]

    result = df[feature_columns].copy()

    # Preserve missingness for train-only imputation.
    # STATS19 negative sentinel codes are not valid categories.
    categorical_columns = [
        "road_type",
        "road_surface_conditions",
        "weather_conditions",
        "light_conditions",
        "junction_detail",
        "junction_control",
        "urban_or_rural_area",
    ]

    for column in categorical_columns:
        result[column] = result[column].mask(
            result[column] < 0
        )

    result["mean_driver_age"] = (
        result["mean_driver_age"].mask(
            result["mean_driver_age"] <= 0
        )
    )

    assert result["collision_index"].is_unique
    assert result["binary_high_risk"].notna().all()

    output = DATA_DIR / "processed_collision_dataset_v2.parquet"

    result.to_parquet(output, index=False)

    print("[+] Output:", output)
    print("[+] Shape:", result.shape)
    print("[+] Unique collisions:", result["collision_index"].nunique())
    print("[+] Target distribution:")
    print(result["binary_high_risk"].value_counts())
    print("[+] Missing values:")
    print(result.isna().sum())

    print("[+] Preprocessing V2 completed.")


if __name__ == "__main__":
    main()