"""Feature configuration for STATS19 severity modelling."""

TARGET_COLUMN = "binary_high_risk"

IDENTIFIER_COLUMNS = [
    "collision_index",
]

TARGET_COLUMNS = [
    "binary_high_risk",
    "target_severity",
]

CATEGORICAL_COLUMNS = [
    "road_type",
    "road_surface_conditions",
    "weather_conditions",
    "light_conditions",
    "junction_detail",
    "junction_control",
    "urban_or_rural_area",
    "has_motorcycle",
    "has_hgv",
    "has_pedestrian",
    "is_weekend",
]

NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "speed_limit",
    "number_of_vehicles",
    "number_of_casualties",
    "mean_driver_age",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS