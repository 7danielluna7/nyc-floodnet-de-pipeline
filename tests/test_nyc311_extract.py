"""Unit tests for the NYC 311 DEP drainage extractor. No live network required."""

from __future__ import annotations

from typing import Any

import pytest

from ingestion.nyc311_extract import (
    DEFAULT_LOOKBACK,
    DEFAULT_PAGE_SIZE,
    SOCRATA_DATASET_URL,
    build_311_query_params,
    build_extract_config,
    iter_311_pages,
    page_cursor,
    parse_args,
    parse_float,
    parse_timestamp,
    resolve_311_inclusive_start,
    resolve_311_watermark,
    transform_311_record,
)


# Verified against a live erm2-nwe9 sample for agency=DEP, complaint_type=Sewer.
SAMPLE_RECORD = {
    "unique_key": "52792116",
    "created_date": "2021-12-13T11:07:00.000",
    "closed_date": "2021-12-13T11:40:00.000",
    "agency": "DEP",
    "agency_name": "Department of Environmental Protection",
    "complaint_type": "Sewer",
    "descriptor": "Sewer Backup (Use Comments) (SA)",
    "descriptor_2": "SA",
    "incident_zip": "11436",
    "incident_address": "117-27 141 STREET",
    "street_name": "141 STREET",
    "cross_street_1": "FOCH BLVD",
    "cross_street_2": "120 AVE",
    "address_type": "ADDRESS",
    "city": "JAMAICA",
    "status": "Closed",
    "resolution_description": (
        "Please call 311 for further information. If you are outside of New York City, "
        "please call (212) NEW-YORK (212-639-9675)."
    ),
    "borough": "QUEENS",
    "latitude": "40.67807107260485",
    "longitude": "-73.80048079417111",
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("40.67807107260485", 40.67807107260485),
        ("-73.80048079417111", -73.80048079417111),
        ("1,234.5", 1234.5),
        (None, None),
        ("", None),
        ("   ", None),
        (64, 64.0),
    ],
)
def test_parse_float(raw: Any, expected: float | None) -> None:
    assert parse_float(raw) == expected


def test_parse_timestamp_iso_and_blank() -> None:
    parsed = parse_timestamp("2021-12-13T11:07:00.000")
    assert parsed is not None
    assert parsed.isoformat() == "2021-12-13T11:07:00"
    assert parse_timestamp(None) is None
    assert parse_timestamp("") is None


def test_transform_311_record_matches_erm2_nwe9_schema() -> None:
    row = transform_311_record(SAMPLE_RECORD)
    assert row is not None
    assert row["unique_key"] == SAMPLE_RECORD["unique_key"]
    assert row["created_date"] == parse_timestamp(SAMPLE_RECORD["created_date"])
    assert row["closed_date"] == parse_timestamp(SAMPLE_RECORD["closed_date"])
    assert row["agency"] == "DEP"
    assert row["complaint_type"] == "Sewer"
    assert row["descriptor"] == SAMPLE_RECORD["descriptor"]
    assert row["borough"] == "QUEENS"
    assert row["incident_zip"] == "11436"
    assert row["incident_address"] == SAMPLE_RECORD["incident_address"]
    assert row["street_name"] == "141 STREET"
    assert row["cross_street_1"] == "FOCH BLVD"
    assert row["cross_street_2"] == "120 AVE"
    assert row["status"] == "Closed"
    assert row["resolution_description"] == SAMPLE_RECORD["resolution_description"]
    assert row["latitude"] == parse_float(SAMPLE_RECORD["latitude"])
    assert row["longitude"] == parse_float(SAMPLE_RECORD["longitude"])


def test_transform_311_record_skips_missing_unique_key() -> None:
    record = dict(SAMPLE_RECORD)
    record.pop("unique_key")
    assert transform_311_record(record) is None


def test_transform_311_record_skips_missing_created_date() -> None:
    record = dict(SAMPLE_RECORD)
    record.pop("created_date")
    assert transform_311_record(record) is None


def test_transform_311_record_allows_missing_optional_location_fields() -> None:
    record = {
        "unique_key": "52792053",
        "created_date": "2021-12-13T23:08:00.000",
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Catch Basin Clogged/Flooding (Use Comments) (SC)",
        "incident_zip": "11226",
        "cross_street_1": "CORTELYOU ROAD",
        "cross_street_2": "ARGYLE ROAD",
        "borough": "BROOKLYN",
        "status": "Closed",
        "latitude": "40.6404324876185",
        "longitude": "-73.96617285207387",
    }
    row = transform_311_record(record)
    assert row is not None
    assert row["incident_address"] is None
    assert row["street_name"] is None
    assert row["cross_street_1"] == "CORTELYOU ROAD"
    assert row["closed_date"] is None


def test_query_params_without_watermark_still_filter_dep_sewer() -> None:
    params = build_311_query_params(watermark=None, limit=1000, offset=0)
    assert params["$limit"] == 1000
    assert params["$offset"] == 0
    assert params["$order"] == "created_date ASC, unique_key ASC"
    assert params["$where"] == "agency='DEP' AND complaint_type='Sewer'"


def test_query_params_with_watermark() -> None:
    params = build_311_query_params(
        watermark="2020-10-01T00:00:00.000",
        limit=500,
        offset=1000,
    )
    assert params["$where"] == (
        "agency='DEP' AND complaint_type='Sewer' "
        "AND created_date > '2020-10-01T00:00:00.000'"
    )
    assert params["$limit"] == 500
    assert params["$offset"] == 1000
    assert params["$order"] == "created_date ASC, unique_key ASC"


def test_query_params_inclusive_historical_start_and_keyset_cursor() -> None:
    inclusive = build_311_query_params(
        watermark="2020-10-01T00:00:00.000",
        limit=1000,
        inclusive_start=True,
    )
    assert "created_date >= '2020-10-01T00:00:00.000'" in str(inclusive["$where"])
    cursor = build_311_query_params(
        watermark="2020-10-01T00:00:00.000",
        limit=1000,
        inclusive_start=True,
        cursor_created="2021-01-02T03:04:05.000",
        cursor_key="52792116",
    )
    assert "$offset" not in cursor
    assert cursor["$where"] == (
        "agency='DEP' AND complaint_type='Sewer' AND "
        "(created_date > '2021-01-02T03:04:05.000' OR "
        "(created_date = '2021-01-02T03:04:05.000' AND unique_key > '52792116'))"
    )


def test_resolve_watermark_default_lookback_and_since() -> None:
    table_value = parse_timestamp("2024-06-01T12:00:00.000")
    assert (
        resolve_311_watermark(full_refresh=False, since=None, table_watermark=None)
        == DEFAULT_LOOKBACK
    )
    assert DEFAULT_LOOKBACK == "2020-10-01T00:00:00.000"
    assert resolve_311_inclusive_start(
        full_refresh=False, since=None, table_watermark=None
    )
    assert (
        resolve_311_watermark(full_refresh=False, since=None, table_watermark=table_value)
        == "2024-06-01T12:00:00.000"
    )
    assert not resolve_311_inclusive_start(
        full_refresh=False, since=None, table_watermark=table_value
    )
    assert (
        resolve_311_watermark(full_refresh=True, since=None, table_watermark=table_value)
        == DEFAULT_LOOKBACK
    )
    assert resolve_311_inclusive_start(
        full_refresh=True, since=None, table_watermark=table_value
    )
    assert (
        resolve_311_watermark(
            full_refresh=True,
            since="2024-01-01T00:00:00",
            table_watermark=table_value,
        )
        == "2024-01-01T00:00:00.000"
    )
    assert (
        resolve_311_watermark(
            full_refresh=False,
            since="2024-01-01",
            table_watermark=None,
        )
        == "2024-01-01T00:00:00.000"
    )


def test_cli_defaults_and_flags() -> None:
    defaults = parse_args([])
    assert defaults.page_size == DEFAULT_PAGE_SIZE
    assert defaults.max_rows is None
    assert defaults.full_refresh is False
    assert defaults.since is None

    args = parse_args(["--since", "2024-01-01", "--limit", "1000", "--max-rows", "3000"])
    config = build_extract_config(args)
    assert config.since == "2024-01-01"
    assert config.page_size == 1000
    assert config.max_rows == 3000
    assert (
        resolve_311_watermark(
            full_refresh=config.full_refresh,
            since=config.since,
            table_watermark=None,
        )
        == "2024-01-01T00:00:00.000"
    )


def test_pagination_stops_when_page_is_short() -> None:
    session = FakeSession(
        [
            [
                {"unique_key": "a", "created_date": "2020-10-01T06:59:00.000"},
                {"unique_key": "b", "created_date": "2020-10-01T07:10:00.000"},
            ],
            [{"unique_key": "c", "created_date": "2020-10-02T08:00:00.000"}],
        ]
    )
    pages = list(
        iter_311_pages(
            session,  # type: ignore[arg-type]
            watermark="2020-10-01T00:00:00.000",
            page_size=2,
            headers={"Accept": "application/json"},
            sleeper=lambda _seconds: None,
            inclusive_start=True,
        )
    )

    assert [len(page) for page in pages] == [2, 1]
    assert len(session.calls) == 2
    assert session.calls[0]["url"] == SOCRATA_DATASET_URL
    assert session.calls[0]["params"]["$offset"] == 0
    assert session.calls[0]["params"]["$limit"] == 2
    assert session.calls[0]["params"]["$where"] == (
        "agency='DEP' AND complaint_type='Sewer' "
        "AND created_date >= '2020-10-01T00:00:00.000'"
    )
    assert "$offset" not in session.calls[1]["params"]
    assert "unique_key > 'b'" in session.calls[1]["params"]["$where"]
    assert session.pages == []
    assert page_cursor(pages[0]) == ("2020-10-01T07:10:00.000", "b")


def test_pagination_stops_on_empty_page() -> None:
    session = FakeSession(
        [
            [
                {"unique_key": "a", "created_date": "2024-01-01T00:00:00.000"},
                {"unique_key": "b", "created_date": "2024-01-01T00:01:00.000"},
            ],
            [],
        ]
    )
    pages = list(
        iter_311_pages(
            session,  # type: ignore[arg-type]
            watermark=None,
            page_size=2,
            headers={"Accept": "application/json"},
            sleeper=lambda _seconds: None,
        )
    )
    assert [len(page) for page in pages] == [2]
    assert len(session.calls) == 2
    assert session.calls[0]["params"]["$where"] == "agency='DEP' AND complaint_type='Sewer'"
