"""Unit tests for the FloodNet Socrata extractor. No live network required."""

from __future__ import annotations

from typing import Any

import pytest

from ingestion.socrata_extract import (
    build_query_params,
    format_socrata_timestamp,
    iter_socrata_pages,
    make_event_id,
    parse_numeric,
    parse_timestamp,
    resolve_watermark,
    transform_record,
)


SAMPLE_RECORD = {
    "sensor_name": "SI - Boundary Ave/Hamden Ave",
    "sensor_id": "SI-hamden-ave-boundary-ave-2x8ck0",
    "flood_start_time": "2026-11-30T10:48:27.000",
    "flood_end_time": "2026-11-30T13:32:26.000",
    "max_depth_inches": "1.81",
    "onset_time_mins": "64",
    "drain_time_mins": "99.98",
    "duration_mins": "163.98",
    "duration_above_4_inches_mins": "0",
    "duration_above_12_inches_mins": "0",
    "duration_above_24_inches_mins": "0",
    "flood_profile_depth_inches": "[0.00, 0.43, 1.81]",
    "flood_profile_time_secs": "[0, 60, 120]",
}


class FakeResponse:
    def __init__(
        self,
        payload: Any,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, pages: list[Any]) -> None:
        self.pages = list(pages)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any], headers: dict[str, str], timeout: float):
        self.calls.append(
            {"url": url, "params": dict(params), "headers": dict(headers), "timeout": timeout}
        )
        if not self.pages:
            raise AssertionError("unexpected extra Socrata request")
        page = self.pages.pop(0)
        if isinstance(page, FakeResponse):
            return page
        return FakeResponse(page)


def test_event_id_is_deterministic_and_sensitive_to_inputs() -> None:
    first = make_event_id("SENSOR-1", "2026-11-30T10:48:27.000")
    second = make_event_id("SENSOR-1", "2026-11-30T10:48:27.000")
    different_sensor = make_event_id("SENSOR-2", "2026-11-30T10:48:27.000")
    different_time = make_event_id("SENSOR-1", "2026-11-30T10:48:28.000")

    assert first == second
    assert first != different_sensor
    assert first != different_time
    assert len(first) == 64
    assert first == make_event_id("SENSOR-1", "2026-11-30T10:48:27.000")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.81", 1.81),
        ("1,234.5", 1234.5),
        (None, None),
        ("", None),
        ("   ", None),
        (64, 64.0),
    ],
)
def test_parse_numeric(raw: Any, expected: float | None) -> None:
    assert parse_numeric(raw) == expected


def test_parse_timestamp_iso_and_blank() -> None:
    parsed = parse_timestamp("2026-11-30T10:48:27.000")
    assert parsed is not None
    assert parsed.isoformat() == "2026-11-30T10:48:27"
    assert parse_timestamp(None) is None
    assert parse_timestamp("") is None


def test_transform_record_matches_aq7i_eu5q_schema() -> None:
    row = transform_record(SAMPLE_RECORD)
    assert row is not None
    assert row["event_id"] == make_event_id(
        SAMPLE_RECORD["sensor_id"], SAMPLE_RECORD["flood_start_time"]
    )
    assert row["sensor_name"] == SAMPLE_RECORD["sensor_name"]
    assert row["sensor_id"] == SAMPLE_RECORD["sensor_id"]
    assert row["flood_start_time"] == parse_timestamp(SAMPLE_RECORD["flood_start_time"])
    assert row["flood_end_time"] == parse_timestamp(SAMPLE_RECORD["flood_end_time"])
    assert row["max_depth_inches"] == 1.81
    assert row["onset_time_mins"] == 64.0
    assert row["drain_time_mins"] == 99.98
    assert row["duration_mins"] == 163.98
    assert row["duration_above_4_inches_mins"] == 0.0
    assert row["duration_above_12_inches_mins"] == 0.0
    assert row["duration_above_24_inches_mins"] == 0.0
    # Keep profile arrays as raw text for the later unnesting PR.
    assert row["flood_profile_depth_inches"] == SAMPLE_RECORD["flood_profile_depth_inches"]
    assert row["flood_profile_time_secs"] == SAMPLE_RECORD["flood_profile_time_secs"]


def test_transform_record_skips_missing_identity() -> None:
    assert transform_record({"sensor_name": "no ids"}) is None


def test_query_params_without_watermark() -> None:
    params = build_query_params(watermark=None, limit=1000, offset=0)
    assert params["$limit"] == 1000
    assert params["$offset"] == 0
    assert params["$order"] == "flood_start_time ASC, sensor_id ASC"
    assert "$where" not in params


def test_query_params_with_watermark() -> None:
    params = build_query_params(
        watermark="2026-11-30T10:48:27.000",
        limit=500,
        offset=1000,
    )
    assert params["$where"] == "flood_start_time > '2026-11-30T10:48:27.000'"
    assert params["$limit"] == 500
    assert params["$offset"] == 1000
    assert params["$order"] == "flood_start_time ASC, sensor_id ASC"


def test_resolve_watermark_modes() -> None:
    table_value = parse_timestamp("2026-11-30T10:48:27.000")
    assert resolve_watermark(full_refresh=False, since=None, table_watermark=None) is None
    assert (
        resolve_watermark(full_refresh=False, since=None, table_watermark=table_value)
        == "2026-11-30T10:48:27.000"
    )
    assert resolve_watermark(full_refresh=True, since=None, table_watermark=table_value) is None
    assert (
        resolve_watermark(
            full_refresh=True,
            since="2026-01-01T00:00:00",
            table_watermark=table_value,
        )
        == "2026-01-01T00:00:00.000"
    )


def test_format_socrata_timestamp_from_datetime() -> None:
    value = parse_timestamp("2026-11-30T10:48:27.000")
    assert format_socrata_timestamp(value) == "2026-11-30T10:48:27.000"


def test_pagination_stops_when_page_is_short() -> None:
    session = FakeSession(
        [
            [{"sensor_id": "a"}, {"sensor_id": "b"}],
            [{"sensor_id": "c"}],
        ]
    )
    pages = list(
        iter_socrata_pages(
            session,  # type: ignore[arg-type]
            watermark="2026-11-01T00:00:00.000",
            page_size=2,
            headers={"Accept": "application/json"},
            sleeper=lambda _seconds: None,
        )
    )

    assert [len(page) for page in pages] == [2, 1]
    assert len(session.calls) == 2
    assert session.calls[0]["params"]["$offset"] == 0
    assert session.calls[0]["params"]["$limit"] == 2
    assert session.calls[0]["params"]["$where"] == (
        "flood_start_time > '2026-11-01T00:00:00.000'"
    )
    assert session.calls[1]["params"]["$offset"] == 2
    assert session.pages == []


def test_pagination_stops_on_empty_page() -> None:
    session = FakeSession([[{"sensor_id": "a"}, {"sensor_id": "b"}], []])
    pages = list(
        iter_socrata_pages(
            session,  # type: ignore[arg-type]
            watermark=None,
            page_size=2,
            headers={"Accept": "application/json"},
            sleeper=lambda _seconds: None,
        )
    )
    assert [len(page) for page in pages] == [2]
    assert len(session.calls) == 2
