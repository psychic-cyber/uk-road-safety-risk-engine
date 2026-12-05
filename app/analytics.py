
"""Historical STATS19 collision severity analytics."""

import pandas as pd


def severity_by_feature(df, feature):
    grouped = (
        df.groupby(feature, dropna=False)["binary_high_risk"]
        .agg(
            total="count",
            high_risk="sum",
        )
        .reset_index()
    )

    grouped["slight"] = (
        grouped["total"] - grouped["high_risk"]
    )

    grouped["high_risk_pct"] = (
        grouped["high_risk"] / grouped["total"] * 100
    ).round(2)

    grouped[feature] = (
        grouped[feature]
        .fillna(-1)
        .astype(int)
        .astype(str)
    )

    return grouped.to_dict(orient="records")


def hourly_patterns(df):
    grouped = (
        df.groupby("hour")["binary_high_risk"]
        .agg(
            total="count",
            high_risk="sum",
        )
        .reset_index()
    )

    grouped["slight"] = (
        grouped["total"] - grouped["high_risk"]
    )

    grouped["high_risk_pct"] = (
        grouped["high_risk"] / grouped["total"] * 100
    ).round(2)

    return grouped.to_dict(orient="records")


def build_analytics(df):
    return {
        "speed_limit": severity_by_feature(
            df, "speed_limit"
        ),
        "light_conditions": severity_by_feature(
            df, "light_conditions"
        ),
        "road_surface_conditions": severity_by_feature(
            df, "road_surface_conditions"
        ),
        "hourly": hourly_patterns(df),
    }
