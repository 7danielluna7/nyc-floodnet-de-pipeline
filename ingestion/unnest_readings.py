"""Unnest FloodNet profile arrays from ``raw.flood_events`` into ``raw.flood_readings``.

Reads Bronze event rows already landed in Postgres. This job never calls Socrata.
Profile columns ``flood_profile_depth_inches`` and ``flood_profile_time_secs`` are
JSON array strings such as ``"[0.00, 2.01, 3.58]"``. Each paired offset becomes
one reading keyed by ``(event_id, reading_offset_secs)``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Iterator, Mapping, Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from ingestion.socrata_extract import CREATE_TABLE_SQL as CREATE_EVENTS_TABLE_SQL
from ingestion.socrata_extract import DatabaseConfig, load_database_config

LOGGER = logging.getLogger("ingestion.unnest_readings")

DEFAULT_BATCH_SIZE = 500
DEFAULT_READINGS_FLUSH_SIZE = 10_000

CREATE_READINGS_TABLE_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.flood_readings (
    event_id TEXT NOT NULL REFERENCES raw.flood_events(event_id) ON DELETE CASCADE,
    sensor_id TEXT NOT NULL,
    reading_offset_secs INTEGER NOT NULL,
    reading_time TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    depth_inches DOUBLE PRECISION NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (event_id, reading_offset_secs)
);

CREATE INDEX IF NOT EXISTS flood_readings_sensor_id_reading_time_idx
    ON raw.flood_readings (sensor_id, reading_time);
"""

CREATE_TEMP_READINGS_SQL = """
CREATE TEMP TABLE IF NOT EXISTS tmp_readings (
    event_id TEXT NOT NULL,
    sensor_id TEXT NOT NULL,
    reading_offset_secs INTEGER NOT NULL,
    reading_time TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    depth_inches DOUBLE PRECISION NOT NULL
);
"""

COPY_TEMP_READINGS_SQL = """
COPY tmp_readings (
    event_id,
    sensor_id,
    reading_offset_secs,
    reading_time,
    depth_inches
) FROM STDIN
"""

UPSERT_FROM_TEMP_SQL = """
INSERT INTO raw.flood_readings (
    event_id,
    sensor_id,
    reading_offset_secs,
    reading_time,
    depth_inches,
    ingested_at
)
SELECT
    event_id,
    sensor_id,
    reading_offset_secs,
    reading_time,
    depth_inches,
    NOW()
FROM tmp_readings
ON CONFLICT (event_id, reading_offset_secs) DO UPDATE SET
    sensor_id = EXCLUDED.sensor_id,
    reading_time = EXCLUDED.reading_time,
    depth_inches = EXCLUDED.depth_inches,
    ingested_at = NOW();
"""

EVENT_COLUMNS_SQL = """
    e.event_id,
    e.sensor_id,
    e.flood_start_time,
    e.flood_profile_depth_inches,
    e.flood_profile_time_secs
"""


@dataclass(frozen=True)
class UnnestConfig:
    database: DatabaseConfig
    full_refresh: bool
    event_id: str | None
    limit: int | None
    batch_size: int
    readings_flush_size: int = DEFAULT_READINGS_FLUSH_SIZE


@dataclass
class UnnestSummary:
    events_scanned: int = 0
    events_unnested: int = 0
    events_skipped: int = 0
    readings_upserted: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "events_scanned": self.events_scanned,
            "events_unnested": self.events_unnested,
            "events_skipped": self.events_skipped,
            "skip_reasons": dict(self.skip_reasons),
            "readings_upserted": self.readings_upserted,
            "elapsed_seconds": self.elapsed_seconds,
        }


def configure_logging() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def parse_profile_array(raw_value: str | None) -> list[float] | None:
    """Parse a JSON array string of numbers, including stringified numbers.

    Returns ``None`` for missing, blank, malformed, or non-list values, and for
    arrays that contain a non-numeric element. An empty JSON array returns ``[]``.
    """
    if raw_value is None:
        return None
    if not isinstance(raw_value, str):
        raw_value = str(raw_value)
    text = raw_value.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(parsed, list):
        return None

    values: list[float] = []
    for item in parsed:
        number = _coerce_profile_number(item)
        if number is None:
            return None
        values.append(number)
    return values


def _coerce_profile_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text.replace(",", ""))
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _is_blank_profile(raw_value: Any) -> bool:
    if raw_value is None:
        return True
    return str(raw_value).strip() == ""


def coerce_flood_start_time(value: Any) -> datetime | None:
    """Normalize a flood start timestamp from Postgres or a test fixture."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _offset_to_int(value: float) -> int | None:
    if not math.isfinite(value):
        return None
    return int(round(value))


def unnest_event_readings(
    event_id: str | None,
    sensor_id: str | None,
    flood_start_time: Any,
    raw_depths: str | None,
    raw_times: str | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Expand one event's parallel profile arrays into reading rows.

    Returns ``(readings, None)`` on success. Malformed, mismatched, or incomplete
    events return ``([], reason)`` so a batch can skip them without aborting.
    Duplicate offsets within the event keep the last observed pair.
    """
    if not event_id or not str(event_id).strip():
        return [], "missing_event_id"
    if not sensor_id or not str(sensor_id).strip():
        return [], "missing_sensor_id"

    start_time = coerce_flood_start_time(flood_start_time)
    if start_time is None:
        return [], "missing_flood_start_time"

    if _is_blank_profile(raw_depths):
        return [], "null_or_empty_depth_profile"
    if _is_blank_profile(raw_times):
        return [], "null_or_empty_time_profile"

    depths = parse_profile_array(raw_depths if isinstance(raw_depths, str) else str(raw_depths))
    times = parse_profile_array(raw_times if isinstance(raw_times, str) else str(raw_times))
    if depths is None:
        return [], "unparseable_depth_profile"
    if times is None:
        return [], "unparseable_time_profile"
    if not depths or not times:
        return [], "empty_profile"
    if len(depths) != len(times):
        return [], "mismatched_profile_lengths"

    # Keep the last pair for a repeated offset so re-runs stay deterministic.
    by_offset: dict[int, dict[str, Any]] = {}
    event_key = str(event_id).strip()
    sensor_key = str(sensor_id).strip()
    for depth, offset_raw in zip(depths, times, strict=True):
        offset_secs = _offset_to_int(offset_raw)
        if offset_secs is None:
            return [], "non_numeric_profile_values"
        by_offset[offset_secs] = {
            "event_id": event_key,
            "sensor_id": sensor_key,
            "reading_offset_secs": offset_secs,
            "reading_time": start_time + timedelta(seconds=offset_secs),
            "depth_inches": float(depth),
        }

    readings = [by_offset[offset] for offset in sorted(by_offset)]
    return readings, None


def unnest_events(
    events: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], UnnestSummary]:
    """Unnest a sequence of event mappings and return readings plus a summary."""
    summary = UnnestSummary()
    skip_counter: Counter[str] = Counter()
    readings: list[dict[str, Any]] = []

    for event in events:
        summary.events_scanned += 1
        event_readings, reason = unnest_event_readings(
            event.get("event_id"),
            event.get("sensor_id"),
            event.get("flood_start_time"),
            event.get("flood_profile_depth_inches"),
            event.get("flood_profile_time_secs"),
        )
        if reason is not None:
            summary.events_skipped += 1
            skip_counter[reason] += 1
            LOGGER.warning(
                "skipping_event event_id=%s reason=%s",
                event.get("event_id"),
                reason,
            )
            continue
        summary.events_unnested += 1
        readings.extend(event_readings)

    summary.skip_reasons = dict(skip_counter)
    return readings, summary


def build_event_select_sql(
    *,
    full_refresh: bool,
    event_id: str | None,
    use_keyset: bool,
) -> str:
    """Build the event scan query for incremental, full-refresh, or single-event runs."""
    clauses = ["FROM raw.flood_events e"]
    where: list[str] = []

    if event_id:
        where.append("e.event_id = %(event_id)s")
    elif not full_refresh:
        where.append(
            "NOT EXISTS ("
            "SELECT 1 FROM raw.flood_readings r WHERE r.event_id = e.event_id"
            ")"
        )

    if use_keyset:
        where.append(
            "("
            "e.flood_start_time > %(after_start)s "
            "OR (e.flood_start_time = %(after_start)s AND e.event_id > %(after_event_id)s)"
            ")"
        )

    sql = f"SELECT {EVENT_COLUMNS_SQL} {' '.join(clauses)}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY e.flood_start_time ASC, e.event_id ASC LIMIT %(batch_size)s"
    return sql


def connect(database: DatabaseConfig) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=database.host,
        port=database.port,
        user=database.user,
        password=database.password,
        dbname=database.dbname,
        row_factory=dict_row,
    )


def ensure_tables(conn: psycopg.Connection[Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(CREATE_EVENTS_TABLE_SQL)
        cur.execute(CREATE_READINGS_TABLE_SQL)
        cur.execute(CREATE_TEMP_READINGS_SQL)
    conn.commit()


def fetch_event_batch(
    conn: psycopg.Connection[Any],
    *,
    full_refresh: bool,
    event_id: str | None,
    batch_size: int,
    after_start: datetime | None,
    after_event_id: str | None,
) -> list[dict[str, Any]]:
    use_keyset = after_start is not None and after_event_id is not None
    sql = build_event_select_sql(
        full_refresh=full_refresh,
        event_id=event_id,
        use_keyset=use_keyset,
    )
    params: dict[str, Any] = {
        "event_id": event_id,
        "batch_size": batch_size,
        "after_start": after_start,
        "after_event_id": after_event_id,
    }
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [dict(row) for row in rows]


def iter_event_batches(
    conn: psycopg.Connection[Any],
    config: UnnestConfig,
) -> Iterator[list[dict[str, Any]]]:
    """Yield event batches with keyset pagination so skipped rows cannot loop."""
    remaining = config.limit
    after_start: datetime | None = None
    after_event_id: str | None = None

    while True:
        batch_size = config.batch_size if remaining is None else min(config.batch_size, remaining)
        if batch_size <= 0:
            return
        batch = fetch_event_batch(
            conn,
            full_refresh=config.full_refresh or bool(config.event_id),
            event_id=config.event_id,
            batch_size=batch_size,
            after_start=after_start,
            after_event_id=after_event_id,
        )
        if not batch:
            return
        yield batch
        if remaining is not None:
            remaining -= len(batch)
        last = batch[-1]
        after_start = coerce_flood_start_time(last.get("flood_start_time"))
        after_event_id = str(last.get("event_id"))
        if config.event_id or len(batch) < batch_size:
            return


def _dedupe_readings(readings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last row for each composite key before COPY/upsert."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for reading in readings:
        key = (str(reading["event_id"]), int(reading["reading_offset_secs"]))
        by_key[key] = dict(reading)
    return list(by_key.values())


def load_readings_batch(
    conn: psycopg.Connection[Any],
    readings: Sequence[Mapping[str, Any]],
) -> int:
    """COPY readings into a temp table and upsert on the composite primary key."""
    if not readings:
        return 0
    unique_readings = _dedupe_readings(readings)
    with conn.cursor() as cur:
        cur.execute("TRUNCATE tmp_readings")
        with cur.copy(COPY_TEMP_READINGS_SQL) as copy:
            for reading in unique_readings:
                copy.write_row(
                    (
                        reading["event_id"],
                        reading["sensor_id"],
                        reading["reading_offset_secs"],
                        reading["reading_time"],
                        reading["depth_inches"],
                    )
                )
        cur.execute(UPSERT_FROM_TEMP_SQL)
    conn.commit()
    return len(unique_readings)


def run_unnest(
    config: UnnestConfig,
    *,
    conn: psycopg.Connection[Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    owns_conn = conn is None
    conn = conn or connect(config.database)
    summary = UnnestSummary()
    skip_counter: Counter[str] = Counter()
    pending_readings: list[dict[str, Any]] = []
    pending_events = 0

    def flush_pending() -> None:
        nonlocal pending_readings, pending_events
        if not pending_readings:
            pending_events = 0
            return
        upserted = load_readings_batch(conn, pending_readings)
        summary.readings_upserted += upserted
        LOGGER.info(
            "batch_complete events_in_batch=%s readings_upserted_in_batch=%s "
            "events_scanned=%s readings_upserted=%s",
            pending_events,
            upserted,
            summary.events_scanned,
            summary.readings_upserted,
        )
        pending_readings = []
        pending_events = 0

    try:
        ensure_tables(conn)
        LOGGER.info(
            "starting_unnest full_refresh=%s event_id=%s limit=%s batch_size=%s",
            config.full_refresh,
            config.event_id,
            config.limit,
            config.batch_size,
        )
        for batch in iter_event_batches(conn, config):
            batch_readings, batch_summary = unnest_events(batch)
            summary.events_scanned += batch_summary.events_scanned
            summary.events_unnested += batch_summary.events_unnested
            summary.events_skipped += batch_summary.events_skipped
            skip_counter.update(batch_summary.skip_reasons)
            pending_readings.extend(batch_readings)
            pending_events += batch_summary.events_unnested
            if (
                pending_events >= config.batch_size
                or len(pending_readings) >= config.readings_flush_size
            ):
                flush_pending()
        flush_pending()
    finally:
        if owns_conn:
            conn.close()

    elapsed = time.perf_counter() - started
    summary.skip_reasons = dict(skip_counter)
    summary.elapsed_seconds = round(elapsed, 3)
    LOGGER.info(
        "unnest_complete events_scanned=%s events_unnested=%s events_skipped=%s "
        "skip_reasons=%s readings_upserted=%s elapsed_seconds=%.3f",
        summary.events_scanned,
        summary.events_unnested,
        summary.events_skipped,
        summary.skip_reasons,
        summary.readings_upserted,
        elapsed,
    )
    return summary.as_dict()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unnest flood profile arrays from raw.flood_events into raw.flood_readings."
        ),
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Re-process every event in raw.flood_events, not only events without readings.",
    )
    parser.add_argument(
        "--event-id",
        help="Process a single event_id from raw.flood_events.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of events processed. Useful for smoke tests.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Events fetched and committed per batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    return parser.parse_args(argv)


def build_unnest_config(args: argparse.Namespace) -> UnnestConfig:
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer")
    event_id = args.event_id.strip() if args.event_id else None
    if args.event_id is not None and not event_id:
        raise ValueError("--event-id must be a non-empty string")
    return UnnestConfig(
        database=load_database_config(),
        full_refresh=args.full_refresh,
        event_id=event_id,
        limit=args.limit,
        batch_size=args.batch_size,
    )


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    load_dotenv()
    args = parse_args(argv)
    config = build_unnest_config(args)
    run_unnest(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
