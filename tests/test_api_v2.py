
"""Integration smoke tests for the UK Road Safety V2 API."""

import math

from app.api_v2 import app


def test_stats():
    client = app.test_client()
    response = client.get("/api/stats")

    assert response.status_code == 200
    data = response.get_json()

    assert data["total_records"] == 101523
    assert data["slight_accidents"] == 74880
    assert data["fatal_serious_accidents"] == 26643
    assert len(data["benchmarks"]) == 7


def test_analytics():
    client = app.test_client()
    response = client.get("/api/analytics")

    assert response.status_code == 200
    data = response.get_json()

    assert len(data["hourly"]) == 24

    for row in data["hourly"]:
        assert row["total"] == (
            row["slight"] + row["high_risk"]
        )


def test_insights():
    client = app.test_client()

    response = client.get("/api/insights")

    assert response.status_code == 200
    data = response.get_json()

    # Inspect actual response schema separately;
    # registration alone does not verify filter behaviour.
    assert isinstance(data, dict)


def test_map_points():
    client = app.test_client()
    response = client.get("/api/map-points")

    assert response.status_code == 200

    points = response.get_json()

    assert isinstance(points, list)
    assert len(points) <= 1200

    for point in points:
        assert -90 <= point["latitude"] <= 90
        assert -180 <= point["longitude"] <= 180


def test_prediction():
    client = app.test_client()

    response = client.post(
        "/api/predict",
        json={
            "speed_limit": 30,
            "road_type": 6,
            "urban_or_rural_area": 1,
            "weather_conditions": 1,
            "light_conditions": 1,
            "road_surface_conditions": 1,
            "has_motorcycle": 0,
            "has_pedestrian": 0,
            "has_hgv": 0,
            "hour": 18,
            "mean_driver_age": 36,
            "number_of_vehicles": 2,
            "number_of_casualties": 1,
        },
    )

    assert response.status_code == 200

    data = response.get_json()

    assert math.isfinite(data["risk_probability"])
    assert 0 <= data["risk_probability"] <= 100
    assert data["decision_threshold"] == 0.55
    assert len(data["local_factors"]) == 5


def test_invalid_hour():
    client = app.test_client()

    response = client.post(
        "/api/predict",
        json={"hour": 99},
    )

    assert response.status_code == 400
