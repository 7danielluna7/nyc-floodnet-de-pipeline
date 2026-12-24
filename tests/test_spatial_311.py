"""Unit tests for 500m Haversine proximity and strictly-prior 311 windows."""

from __future__ import annotations

from datetime import date, timedelta

from ml.spatial_311 import (
    haversine_meters,
    is_catch_basin_descriptor,
    is_within_500m,
    nearby_ticket_counts_by_date,
    rolling_311_features_for_spine,
    strictly_prior_rolling_sum,
)


def test_haversine_zero_for_identical_points() -> None:
    assert haversine_meters(40.68, -73.99, 40.68, -73.99) == 0.0


def test_haversine_500m_north_south_threshold() -> None:
    sensor_lat = 40.6800
    sensor_lon = -73.9900
    # 0.004 degrees of latitude is about 445 m; 0.0055 degrees is about 611 m.
    near_lat = sensor_lat + 0.0040
    far_lat = sensor_lat + 0.0055
    near_m = haversine_meters(sensor_lat, sensor_lon, near_lat, sensor_lon)
    far_m = haversine_meters(sensor_lat, sensor_lon, far_lat, sensor_lon)
    assert 400.0 < near_m < 500.0
    assert far_m > 500.0
    assert is_within_500m(sensor_lat, sensor_lon, near_lat, sensor_lon)
    assert not is_within_500m(sensor_lat, sensor_lon, far_lat, sensor_lon)


def test_bounding_box_rejects_points_outside_prefilter() -> None:
    assert not is_within_500m(40.68, -73.99, 40.70, -73.99)
    assert not is_within_500m(40.68, -73.99, 40.68, -73.97)


def test_null_coordinates_are_ignored_in_daily_aggregation() -> None:
    tickets = [
        {
            "ticket_date": date(2024, 6, 1),
            "latitude": None,
            "longitude": -73.99,
            "descriptor": "Catch Basin Clogged/Flooding (Use Comments) (SC)",
        },
        {
            "ticket_date": date(2024, 6, 1),
            "latitude": 40.6801,
            "longitude": -73.9901,
            "descriptor": "Catch Basin Search (SC2)",
        },
        {
            "ticket_date": date(2024, 6, 1),
            "latitude": 40.6801,
            "longitude": -73.9901,
            "descriptor": "Sewer Backup (Use Comments) (SA)",
        },
        {
            "ticket_date": date(2024, 6, 1),
            "latitude": 40.80,
            "longitude": -73.99,
            "descriptor": "Catch Basin Grating Missing (SA4)",
        },
    ]
    daily = nearby_ticket_counts_by_date(40.68, -73.99, tickets)
    assert daily[date(2024, 6, 1)]["tickets"] == 2
    assert daily[date(2024, 6, 1)]["catch_basin"] == 1


def test_catch_basin_descriptor_matches_live_311_values() -> None:
    assert is_catch_basin_descriptor("Catch Basin Clogged/Flooding (Use Comments) (SC)")
    assert is_catch_basin_descriptor("Catch Basin Sunken/Damaged/Raised (SC1)")
    assert is_catch_basin_descriptor("Catch Basin Search (SC2)")
    assert is_catch_basin_descriptor("Catch Basin Grating Missing (SA4)")
    assert is_catch_basin_descriptor(
        "Catch Basin Connection Broken *Dep Internal Use Only* (SC5)"
    )
    assert not is_catch_basin_descriptor("Sewer Backup (Use Comments) (SA)")
    assert not is_catch_basin_descriptor("Street Flooding (SJ)")


def test_strictly_prior_window_excludes_same_day_tickets() -> None:
    daily = [0, 4, 0, 3, 1]
    rolled = strictly_prior_rolling_sum(daily, 2)
    assert rolled == [0, 0, 4, 4, 3]
    assert rolled[1] == 0
    assert daily[1] == 4


def test_rolling_features_use_prior_days_only_and_preserve_spine_length() -> None:
    start = date(2024, 6, 1)
    obs_dates = [start + timedelta(days=offset) for offset in range(10)]
    daily = {
        start + timedelta(days=2): {"tickets": 5, "catch_basin": 2},
        start + timedelta(days=3): {"tickets": 7, "catch_basin": 1},
    }
    features = rolling_311_features_for_spine(obs_dates, daily)
    assert len(features) == len(obs_dates)
    day_of_spike = features[2]
    day_after_spike = features[3]
    assert day_of_spike["nearby_311_tickets_500m_7d"] == 0
    assert day_after_spike["nearby_311_tickets_500m_7d"] == 5
    assert features[4]["nearby_311_tickets_500m_7d"] == 12
    assert features[3]["nearby_311_catch_basin_500m_30d"] == 2
    assert features[4]["nearby_311_catch_basin_500m_30d"] == 3
    assert all(item["nearby_311_tickets_500m_7d"] >= 0 for item in features)
