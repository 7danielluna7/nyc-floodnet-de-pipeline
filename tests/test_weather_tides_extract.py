"""Offline tests for weather, tides, and sensor-metadata extraction."""

from __future__ import annotations

from datetime import date
from typing import Any

from ingestion.weather_tides_extract import (
    DEFAULT_SINCE,
    NOAA_MAX_RANGE_DAYS,
    build_extract_config,
    build_noaa_params,
    build_open_meteo_params,
    iter_year_chunks,
    noaa_chunk_is_within_limit,
    parse_args,
    parse_noaa_high_low,
    parse_open_meteo_daily,
    parse_sensor_deployed_date,
    resolve_start_date,
    transform_sensor_metadata_record,
)


# Verified against live Open-Meteo archive JSON for NYC on 2024-01-01..03.
OPEN_METEO_PAYLOAD = {
    "latitude": 40.738136,
    "longitude": -74.04254,
    "timezone": "America/New_York",
    "daily_units": {
        "time": "iso8601",
        "precipitation_sum": "mm",
        "rain_sum": "mm",
        "precipitation_hours": "h",
        "wind_speed_10m_max": "km/h",
        "temperature_2m_mean": "°C",
    },
    "daily": {
        "time": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "precipitation_sum": [0.0, 1.2, None],
        "rain_sum": [0.0, 1.2, 0.0],
        "precipitation_hours": [0.0, 3.0, 0.0],
        "wind_speed_10m_max": [14.3, 12.8, 14.4],
        "temperature_2m_mean": [3.3, -0.1, 1.4],
    },
}

# Verified against live NOAA CO-OPS high_low JSON for station 8518750.
NOAA_PAYLOAD = {
    "metadata": {
        "id": "8518750",
        "name": "The Battery",
        "lat": "40.7006",
        "lon": "-74.0142",
    },
    "data": [
        {"t": "2024-01-01 04:48", "v": "1.631", "ty": "L ", "f": "0,0"},
        {"t": "2024-01-01 11:48", "v": "5.289", "ty": "HH", "f": "0,0"},
        {"t": "2024-01-01 17:36", "v": "1.394", "ty": "LL", "f": "0,0"},
        {"t": "2024-01-02 00:48", "v": "4.843", "ty": "H ", "f": "0,0"},
        {"t": "2024-01-02 05:42", "v": "1.834", "ty": "L ", "f": "0,0"},
    ],
}

SENSOR_METADATA_RECORD = {
    "sensor_name": "BK - Richardson St/N 11th St",
    "sensor_id": "BK-richardson-st-n-11th-st-1x59w1",
    "date_installed": "2024-06-06T00:00:00.000",
    "borough": "Brooklyn",
    "latitude": "40.718566",
    "longitude": "-73.952866",
    "tidally_influenced": "No",
}


def test_parse_open_meteo_daily_maps_verified_keys() -> None:
    rows = parse_open_meteo_daily(OPEN_METEO_PAYLOAD)
    assert [row["obs_date"] for row in rows] == [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert rows[1]["precipitation_sum_mm"] == 1.2
    assert rows[1]["rain_sum_mm"] == 1.2
    assert rows[1]["precipitation_hours"] == 3.0
    assert rows[0]["wind_speed_10m_max"] == 14.3
    assert rows[2]["precipitation_sum_mm"] is None
    assert rows[2]["temperature_2m_mean_c"] == 1.4


def test_parse_noaa_high_low_aggregates_daily_max_min_range() -> None:
    rows = parse_noaa_high_low(NOAA_PAYLOAD)
    assert len(rows) == 2
    first = rows[0]
    assert first["obs_date"] == date(2024, 1, 1)
    assert first["max_tide_ft"] == 5.289
    assert first["min_tide_ft"] == 1.394
    assert abs(first["tide_range_ft"] - (5.289 - 1.394)) < 1e-9


def test_parse_noaa_error_payload_raises() -> None:
    payload = {
        "error": {
            "message": (
                " Wrong Date: The requested begin/end date or range are not valid.  "
                "Range Limit Exceeded: The size limit for data retrieval for this product is 365 days "
            )
        }
    }
    try:
        parse_noaa_high_low(payload)
    except ValueError as exc:
        assert "Range Limit Exceeded" in str(exc)
    else:
        raise AssertionError("expected NOAA error payload to raise")


def test_iter_year_chunks_splits_multi_year_range() -> None:
    chunks = list(iter_year_chunks(date(2020, 11, 1), date(2022, 2, 15)))
    assert chunks == [
        (date(2020, 11, 1), date(2020, 12, 31)),
        (date(2021, 1, 1), date(2021, 12, 31)),
        (date(2022, 1, 1), date(2022, 2, 15)),
    ]
    for start, end in chunks:
        assert noaa_chunk_is_within_limit(start, end)
        assert (end - start).days + 1 <= NOAA_MAX_RANGE_DAYS


def test_iter_year_chunks_splits_leap_year_to_365_days() -> None:
    chunks = list(iter_year_chunks(date(2024, 1, 1), date(2024, 12, 31)))
    assert chunks == [
        (date(2024, 1, 1), date(2024, 12, 30)),
        (date(2024, 12, 31), date(2024, 12, 31)),
    ]
    for start, end in chunks:
        assert noaa_chunk_is_within_limit(start, end)


def test_resolve_start_date_watermark_and_overrides() -> None:
    assert (
        resolve_start_date(
            full_refresh=False,
            since=None,
            weather_watermark=None,
            tides_watermark=None,
        )
        == DEFAULT_SINCE
    )
    assert resolve_start_date(
        full_refresh=False,
        since=None,
        weather_watermark=date(2024, 6, 10),
        tides_watermark=date(2024, 6, 8),
    ) == date(2024, 6, 8)
    assert resolve_start_date(
        full_refresh=True,
        since=None,
        weather_watermark=date(2024, 6, 10),
        tides_watermark=date(2024, 6, 8),
    ) == DEFAULT_SINCE
    assert resolve_start_date(
        full_refresh=False,
        since=date(2021, 1, 1),
        weather_watermark=date(2024, 6, 10),
        tides_watermark=date(2024, 6, 8),
    ) == date(2021, 1, 1)


def test_cli_defaults_and_request_params() -> None:
    args = parse_args([])
    assert args.since is None
    assert args.full_refresh is False
    config = build_extract_config(parse_args(["--since", "2020-11-01", "--end-date", "2020-11-03"]))
    assert config.since == date(2020, 11, 1)
    assert config.end_date == date(2020, 11, 3)

    weather_params = build_open_meteo_params(date(2020, 11, 1), date(2020, 11, 3))
    assert weather_params["latitude"] == 40.7128
    assert weather_params["longitude"] == -74.0060
    assert weather_params["timezone"] == "America/New_York"
    assert "precipitation_sum" in str(weather_params["daily"])
    assert "temperature_2m_mean" in str(weather_params["daily"])

    noaa_params = build_noaa_params(date(2020, 11, 1), date(2020, 11, 3))
    assert noaa_params["station"] == "8518750"
    assert noaa_params["product"] == "high_low"
    assert noaa_params["datum"] == "MLLW"
    assert noaa_params["units"] == "english"
    assert noaa_params["time_zone"] == "lst_ldt"
    assert noaa_params["format"] == "json"
    assert noaa_params["begin_date"] == "20201101"


def test_transform_sensor_metadata_record() -> None:
    row = transform_sensor_metadata_record(SENSOR_METADATA_RECORD)
    assert row is not None
    assert row["sensor_id"] == "BK-richardson-st-n-11th-st-1x59w1"
    assert row["latitude"] == 40.718566
    assert row["longitude"] == -73.952866
    assert row["date_deployed"] == date(2024, 6, 6)
    assert parse_sensor_deployed_date({"date_deployed": "2023-09-21"}) == date(2023, 9, 21)
    assert transform_sensor_metadata_record({"sensor_name": "missing-id"}) is None
