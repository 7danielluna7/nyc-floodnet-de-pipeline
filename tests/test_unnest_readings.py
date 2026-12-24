"""Unit tests for FloodNet profile unnesting. No database or network required."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from ingestion.unnest_readings import (
    UnnestConfig,
    build_event_select_sql,
    build_unnest_config,
    load_database_config,
    parse_args,
    parse_profile_array,
    run_unnest,
    unnest_event_readings,
    unnest_events,
)
from ingestion.socrata_extract import DatabaseConfig


START = datetime(2026, 11, 30, 10, 48, 27)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[0.00, 2.01, 3.58]", [0.00, 2.01, 3.58]),
        ("[0, 60, 120]", [0.0, 60.0, 120.0]),
        ('["0.00", "2.01", "3.58"]', [0.00, 2.01, 3.58]),
        ("[]", []),
        ("  [1.5, 2.5]  ", [1.5, 2.5]),
        (None, None),
        ("", None),
        ("   ", None),
        ("[0.00, 2.01", None),
        ("not-json", None),
        ('{"depth": 1}', None),
        ("1.81", None),
        ('"[]"', None),
        ("[1.0, true]", None),
        ('[1.0, "abc"]', None),
        ("[1.0, null]", None),
    ],
)
def test_parse_profile_array(raw: str | None, expected: list[float] | None) -> None:
    assert parse_profile_array(raw) == expected


def test_unnest_event_readings_computes_reading_times_and_depths() -> None:
    readings, reason = unnest_event_readings(
        "event-1",
        "SENSOR-1",
        START,
        "[0.00, 2.01, 3.58]",
        "[0, 60, 120]",
    )

    assert reason is None
    assert len(readings) == 3
    assert readings[0] == {
        "event_id": "event-1",
        "sensor_id": "SENSOR-1",
        "reading_offset_secs": 0,
        "reading_time": datetime(2026, 11, 30, 10, 48, 27),
        "depth_inches": 0.00,
    }
    assert readings[1]["reading_offset_secs"] == 60
    assert readings[1]["reading_time"] == datetime(2026, 11, 30, 10, 49, 27)
    assert readings[1]["depth_inches"] == 2.01
    assert readings[2]["reading_offset_secs"] == 120
    assert readings[2]["reading_time"] == datetime(2026, 11, 30, 10, 50, 27)
    assert readings[2]["depth_inches"] == 3.58


def test_unnest_event_readings_rounds_offsets_and_accepts_string_start() -> None:
    readings, reason = unnest_event_readings(
        "event-1",
        "SENSOR-1",
        "2026-11-30T10:48:27.000",
        "[1.25]",
        "[59.6]",
    )
    assert reason is None
    assert readings[0]["reading_offset_secs"] == 60
    assert readings[0]["reading_time"] == datetime(2026, 11, 30, 10, 49, 27)
    assert readings[0]["depth_inches"] == 1.25


@pytest.mark.parametrize(
    ("depths", "times", "start", "reason"),
    [
        (None, "[0, 60]", START, "null_or_empty_depth_profile"),
        ("", "[0, 60]", START, "null_or_empty_depth_profile"),
        ("[0.0, 1.0]", None, START, "null_or_empty_time_profile"),
        ("[]", "[]", START, "empty_profile"),
        ("[0.0, 1.0]", "[0]", START, "mismatched_profile_lengths"),
        ("[0.0, abc]", "[0, 60]", START, "unparseable_depth_profile"),
        ("[0.0, 1.0]", "[0, nope]", START, "unparseable_time_profile"),
        ("[0.0]", "[0]", None, "missing_flood_start_time"),
        ("[0.0]", "[0]", "", "missing_flood_start_time"),
    ],
)
def test_unnest_event_readings_skips_invalid_events(
    depths: str | None,
    times: str | None,
    start: Any,
    reason: str,
) -> None:
    readings, skip_reason = unnest_event_readings(
        "event-1",
        "SENSOR-1",
        start,
        depths,
        times,
    )
    assert readings == []
    assert skip_reason == reason


def test_unnest_event_readings_keeps_last_duplicate_offset() -> None:
    readings, reason = unnest_event_readings(
        "event-1",
        "SENSOR-1",
        START,
        "[1.00, 2.00, 3.00]",
        "[0, 60, 60]",
    )
    assert reason is None
    assert [row["reading_offset_secs"] for row in readings] == [0, 60]
    assert readings[1]["depth_inches"] == 3.00
    assert readings[1]["reading_time"] == datetime(2026, 11, 30, 10, 49, 27)


def test_unnest_events_summarizes_skips_without_aborting() -> None:
    events = [
        {
            "event_id": "good",
            "sensor_id": "S1",
            "flood_start_time": START,
            "flood_profile_depth_inches": "[0.0, 1.5]",
            "flood_profile_time_secs": "[0, 60]",
        },
        {
            "event_id": "bad-length",
            "sensor_id": "S2",
            "flood_start_time": START,
            "flood_profile_depth_inches": "[0.0, 1.5]",
            "flood_profile_time_secs": "[0]",
        },
        {
            "event_id": "missing-start",
            "sensor_id": "S3",
            "flood_start_time": None,
            "flood_profile_depth_inches": "[0.0]",
            "flood_profile_time_secs": "[0]",
        },
    ]

    readings, summary = unnest_events(events)

    assert len(readings) == 2
    assert summary.events_scanned == 3
    assert summary.events_unnested == 1
    assert summary.events_skipped == 2
    assert summary.skip_reasons == {
        "mismatched_profile_lengths": 1,
        "missing_flood_start_time": 1,
    }


def test_incremental_select_sql_uses_not_exists_and_stable_order() -> None:
    sql = build_event_select_sql(full_refresh=False, event_id=None, use_keyset=False)
    assert "NOT EXISTS" in sql
    assert "raw.flood_readings" in sql
    assert "ORDER BY e.flood_start_time ASC, e.event_id ASC" in sql
    assert "LIMIT %(batch_size)s" in sql


def test_full_refresh_select_sql_reads_all_events() -> None:
    sql = build_event_select_sql(full_refresh=True, event_id=None, use_keyset=True)
    assert "NOT EXISTS" not in sql
    assert "e.flood_start_time > %(after_start)s" in sql
    assert "ORDER BY e.flood_start_time ASC, e.event_id ASC" in sql


def test_event_id_select_sql_targets_one_event() -> None:
    sql = build_event_select_sql(full_refresh=False, event_id="abc", use_keyset=False)
    assert "e.event_id = %(event_id)s" in sql
    assert "NOT EXISTS" not in sql


def test_cli_defaults_and_flags() -> None:
    defaults = parse_args([])
    assert defaults.full_refresh is False
    assert defaults.event_id is None
    assert defaults.limit is None
    assert defaults.batch_size == 500

    args = parse_args(
        ["--full-refresh", "--event-id", "evt-9", "--limit", "10", "--batch-size", "25"]
    )
    config = build_unnest_config(args)
    assert config.full_refresh is True
    assert config.event_id == "evt-9"
    assert config.limit == 10
    assert config.batch_size == 25


def test_load_database_config_matches_socrata_env_pattern() -> None:
    config = load_database_config(
        {
            "POSTGRES_HOST": "127.0.0.1",
            "POSTGRES_PORT": "5432",
            "POSTGRES_DB": "floodnet",
            "POSTGRES_USER": "floodnet",
            "POSTGRES_PASSWORD": "floodnet_dev_password",
        }
    )
    assert config.host == "127.0.0.1"
    assert config.port == 5432
    assert config.dbname == "floodnet"
    assert config.user == "floodnet"


class FakeCopy:
    def __init__(self, sink: list[tuple[Any, ...]]) -> None:
        self.sink = sink

    def __enter__(self) -> FakeCopy:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def write_row(self, row: tuple[Any, ...]) -> None:
        self.sink.append(tuple(row))


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        self.conn.executed.append((sql, params))
        normalized = " ".join(sql.split())
        if "FROM raw.flood_events" in normalized:
            self._rows = self.conn.next_event_batch(params or {})
        else:
            self._rows = []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def copy(self, sql: str) -> FakeCopy:
        self.conn.executed.append((sql, None))
        return FakeCopy(self.conn.copied_rows)


class FakeConnection:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = list(events)
        self.executed: list[tuple[str, dict[str, Any] | None]] = []
        self.copied_rows: list[tuple[Any, ...]] = []
        self.commits = 0
        self.closed = False
        self._served = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def close(self) -> None:
        self.closed = True

    def next_event_batch(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        batch_size = int(params.get("batch_size") or 0)
        remaining = self.events[self._served : self._served + batch_size]
        self._served += len(remaining)
        return remaining


def test_run_unnest_batches_with_mocked_connection() -> None:
    events = [
        {
            "event_id": "evt-a",
            "sensor_id": "S1",
            "flood_start_time": START,
            "flood_profile_depth_inches": "[0.00, 1.25]",
            "flood_profile_time_secs": "[0, 60]",
        },
        {
            "event_id": "evt-b",
            "sensor_id": "S2",
            "flood_start_time": START,
            "flood_profile_depth_inches": "[0.40]",
            "flood_profile_time_secs": "[0, 60]",
        },
        {
            "event_id": "evt-c",
            "sensor_id": "S3",
            "flood_start_time": START,
            "flood_profile_depth_inches": "[2.50]",
            "flood_profile_time_secs": "[30]",
        },
    ]
    conn = FakeConnection(events)
    config = UnnestConfig(
        database=DatabaseConfig(
            host="127.0.0.1",
            port=5432,
            user="floodnet",
            password="floodnet_dev_password",
            dbname="floodnet",
        ),
        full_refresh=False,
        event_id=None,
        limit=None,
        batch_size=2,
    )

    summary = run_unnest(config, conn=conn)  # type: ignore[arg-type]

    assert summary["events_scanned"] == 3
    assert summary["events_unnested"] == 2
    assert summary["events_skipped"] == 1
    assert summary["skip_reasons"] == {"mismatched_profile_lengths": 1}
    assert summary["readings_upserted"] == 3
    assert summary["elapsed_seconds"] >= 0
    assert conn.closed is False
    copied_keys = {(row[0], row[2]) for row in conn.copied_rows}
    assert copied_keys == {("evt-a", 0), ("evt-a", 60), ("evt-c", 30)}
    assert any("ON CONFLICT (event_id, reading_offset_secs)" in sql for sql, _ in conn.executed)
    assert any("COPY tmp_readings" in sql for sql, _ in conn.executed)
