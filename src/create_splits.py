"""Create reproducible stratified data splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_config import FEATURE_COLUMNS, TARGET_COLUMN


DATA_PATH = Path("data/processed_collision_dataset_v2.parquet")
OUTPUT_DIR = Path("data/splits_v2")
RANDOM_STATE = 42


def main():
    df = pd.read_parquet(DATA_PATH)

    assert df["collision_index"].is_unique
    assert df[TARGET_COLUMN].notna().all()

    # First split: 80% development, 20% untouched test
    development, test = train_test_split(
        df,
        test_size=0.20,
        stratify=df[TARGET_COLUMN],
        random_state=RANDOM_STATE,
    )

    # Second split: 75% train, 25% validation
    # Produces 60/20/20 of the complete dataset
    train, validation = train_test_split(
        development,
        test_size=0.25,
        stratify=development[TARGET_COLUMN],
        random_state=RANDOM_STATE,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    for name, subset in splits.items():
        path = OUTPUT_DIR / f"{name}.parquet"
        subset.to_parquet(path, index=False)

        print(f"\n{name.upper()}")
        print("Rows:", len(subset))
        print("High-risk ratio:",
              round(subset[TARGET_COLUMN].mean() * 100, 2))
        print("Saved:", path)

    train_ids = set(train["collision_index"])
    val_ids = set(validation["collision_index"])
    test_ids = set(test["collision_index"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert sum(map(len, splits.values())) == len(df)

    for subset in splits.values():
        assert set(FEATURE_COLUMNS).issubset(subset.columns)

    print("\n[PASS] All splits are disjoint and stratified.")
    print("[PASS] Total records preserved.")


if __name__ == "__main__":
    main()