"""Incremental Socrata extractor for NYC FloodNet flood events.

Pulls ``aq7i-eu5q`` from NYC Open Data and upserts typed rows into
``raw.flood_events``. Depth/time profile arrays stay as raw text so a later
job can unnest them from Postgres without re-fetching the API.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Mapping, Sequence

import psycopg
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

LOGGER = logging.getLogger("ingestion.socrata_extract")

SOCRATA_DATASET_URL = "https://data.cityofnewyork.us/resource/aq7i-eu5q.json"
DEFAULT_PAGE_SIZE = 1000
HTTP_TIMEOUT_SECONDS = 30
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 1.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

CREATE_TABLE_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.flood_events (
    event_id TEXT PRIMARY KEY,
    sensor_name TEXT,
    sensor_id TEXT NOT NULL,
    flood_start_time TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    flood_end_time TIMESTAMP WITHOUT TIME ZONE,
    max_depth_inches DOUBLE PRECISION,
    onset_time_mins DOUBLE PRECISION,
    drain_time_mins DOUBLE PRECISION,
    duration_mins DOUBLE PRECISION,
    duration_above_4_inches_mins DOUBLE PRECISION,
    duration_above_12_inches_mins DOUBLE PRECISION,
    duration_above_24_inches_mins DOUBLE PRECISION,
    flood_profile_depth_inches TEXT,
    flood_profile_time_secs TEXT,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS flood_events_flood_start_time_idx
    ON raw.flood_events (flood_start_time);
"""

UPSERT_SQL = """
INSERT INTO raw.flood_events (
    event_id,
    sensor_name,
    sensor_id,
    flood_start_time,
    flood_end_time,
    max_depth_inches,
    onset_time_mins,
    drain_time_mins,
    duration_mins,
    duration_above_4_inches_mins,
    duration_above_12_inches_mins,
    duration_above_24_inches_mins,
    flood_profile_depth_inches,
    flood_profile_time_secs,
    ingested_at
) VALUES (
    %(event_id)s,
    %(sensor_name)s,
    %(sensor_id)s,
    %(flood_start_time)s,
    %(flood_end_time)s,
    %(max_depth_inches)s,
    %(onset_time_mins)s,
    %(drain_time_mins)s,
    %(duration_mins)s,
    %(duration_above_4_inches_mins)s,
    %(duration_above_12_inches_mins)s,
    %(duration_above_24_inches_mins)s,
    %(flood_profile_depth_inches)s,
    %(flood_profile_time_secs)s,
    NOW()
)
ON CONFLICT (event_id) DO UPDATE SET
    sensor_name = EXCLUDED.sensor_name,
    sensor_id = EXCLUDED.sensor_id,
    flood_start_time = EXCLUDED.flood_start_time,
    flood_end_time = EXCLUDED.flood_end_time,
    max_depth_inches = EXCLUDED.max_depth_inches,
    onset_time_mins = EXCLUDED.onset_time_mins,
    drain_time_mins = EXCLUDED.drain_time_mins,
    duration_mins = EXCLUDED.duration_mins,
    duration_above_4_inches_mins = EXCLUDED.duration_above_4_inches_mins,
    duration_above_12_inches_mins = EXCLUDED.duration_above_12_inches_mins,
    duration_above_24_inches_mins = EXCLUDED.duration_above_24_inches_mins,
    flood_profile_depth_inches = EXCLUDED.flood_profile_depth_inches,
    flood_profile_time_secs = EXCLUDED.flood_profile_time_secs,
    ingested_at = NOW();
"""

NUMERIC_FIELDS = (
    "max_depth_inches",
    "onset_time_mins",
    "drain_time_mins",
    "duration_mins",
    "duration_above_4_inches_mins",
    "duration_above_12_inches_mins",
    "duration_above_24_inches_mins",
)


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    user: str
    password: str
    dbname: str


@dataclass(frozen=True)
class ExtractConfig:
    database: DatabaseConfig
    socrata_app_token: str | None
    page_size: int
    max_rows: int | None
    full_refresh: bool
    since: str | None
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS


def configure_logging() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def load_database_config(environ: Mapping[str, str] | None = None) -> DatabaseConfig:
    env = environ if environ is not None else os.environ
    return DatabaseConfig(
        host=env.get("POSTGRES_HOST", "127.0.0.1"),
        port=int(env.get("POSTGRES_PORT", "5432")),
        user=env.get("POSTGRES_USER", "floodnet"),
        password=env.get("POSTGRES_PASSWORD", "floodnet_dev_password"),
        dbname=env.get("POSTGRES_DB", "floodnet"),
    )


def make_event_id(sensor_id: str, flood_start_time: str) -> str:
    """Return a stable SHA-256 id for one sensor flood event."""
    payload = f"{sensor_id}|{flood_start_time}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_numeric(value: Any) -> float | None:
    """Parse Socrata numeric strings, including blanks and comma separators."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        LOGGER.warning("unparseable_numeric value=%r", value)
        return None


def parse_timestamp(value: Any) -> datetime | None:
    """Parse Socrata ISO timestamps into naive datetimes."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        LOGGER.warning("unparseable_timestamp value=%r", value)
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def format_socrata_timestamp(value: Any) -> str | None:
    """Format a watermark value as a Socrata floating timestamp literal."""
    if value is None:
        return None
    if isinstance(value, datetime):
        naive = value
        if naive.tzinfo is not None:
            naive = naive.astimezone(timezone.utc).replace(tzinfo=None)
        millis = naive.microsecond // 1000
        return naive.strftime("%Y-%m-%dT%H:%M:%S") + f".{millis:03d}"
    parsed = parse_timestamp(value)
    if parsed is None:
        text = str(value).strip()
        return text or None
    return format_socrata_timestamp(parsed)


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def transform_record(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Map one Socrata JSON object onto the raw.flood_events column layout."""
    sensor_id = optional_text(record.get("sensor_id"))
    flood_start_raw = optional_text(record.get("flood_start_time"))
    if not sensor_id or not flood_start_raw:
        LOGGER.warning(
            "skipping_record missing_identity sensor_id=%r flood_start_time=%r",
            record.get("sensor_id"),
            record.get("flood_start_time"),
        )
        return None

    flood_start_time = parse_timestamp(flood_start_raw)
    if flood_start_time is None:
        LOGGER.warning(
            "skipping_record invalid_flood_start_time sensor_id=%s value=%r",
            sensor_id,
            flood_start_raw,
        )
        return None

    transformed: dict[str, Any] = {
        "event_id": make_event_id(sensor_id, flood_start_raw),
        "sensor_name": optional_text(record.get("sensor_name")),
        "sensor_id": sensor_id,
        "flood_start_time": flood_start_time,
        "flood_end_time": parse_timestamp(record.get("flood_end_time")),
        "flood_profile_depth_inches": optional_text(
            record.get("flood_profile_depth_inches")
        ),
        "flood_profile_time_secs": optional_text(record.get("flood_profile_time_secs")),
    }
    for field in NUMERIC_FIELDS:
        transformed[field] = parse_numeric(record.get(field))
    return transformed


def transform_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        transformed = transform_record(record)
        if transformed is not None:
            rows.append(transformed)
    return rows


def build_query_params(
    *,
    watermark: str | None,
    limit: int,
    offset: int,
) -> dict[str, str | int]:
    """Build Socrata SODA query parameters for one page."""
    params: dict[str, str | int] = {
        "$limit": limit,
        "$offset": offset,
        "$order": "flood_start_time ASC, sensor_id ASC",
    }
    if watermark:
        params["$where"] = f"flood_start_time > '{watermark}'"
    return params


def resolve_watermark(
    *,
    full_refresh: bool,
    since: str | None,
    table_watermark: Any,
) -> str | None:
    if since:
        return format_socrata_timestamp(since)
    if full_refresh:
        return None
    return format_socrata_timestamp(table_watermark)


def request_headers(app_token: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if app_token:
        headers["X-App-Token"] = app_token
    return headers


def _retry_delay_seconds(attempt: int, response: requests.Response | None) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 0.0)
            except ValueError:
                pass
    return INITIAL_BACKOFF_SECONDS * (2**attempt)


def fetch_page(
    session: requests.Session,
    *,
    params: Mapping[str, str | int],
    headers: Mapping[str, str],
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    sleeper: Any = time.sleep,
) -> list[dict[str, Any]]:
    """GET one Socrata page, retrying transient 429/5xx and network errors."""
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        response: requests.Response | None = None
        try:
            response = session.get(
                SOCRATA_DATASET_URL,
                params=dict(params),
                headers=dict(headers),
                timeout=timeout_seconds,
            )
            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = _retry_delay_seconds(attempt, response)
                LOGGER.warning(
                    "retryable_http status=%s attempt=%s delay_seconds=%.2f",
                    response.status_code,
                    attempt + 1,
                    delay,
                )
                sleeper(delay)
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError("Socrata response was not a JSON array")
            return payload
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            delay = _retry_delay_seconds(attempt, response)
            LOGGER.warning(
                "retryable_network error=%s attempt=%s delay_seconds=%.2f",
                exc,
                attempt + 1,
                delay,
            )
            sleeper(delay)
    if last_error is not None:
        raise last_error
    raise RuntimeError(
        f"Socrata request failed after {MAX_RETRIES} attempts for params={dict(params)}"
    )


def iter_socrata_pages(
    session: requests.Session,
    *,
    watermark: str | None,
    page_size: int,
    headers: Mapping[str, str],
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    max_rows: int | None = None,
    sleeper: Any = time.sleep,
) -> Iterator[list[dict[str, Any]]]:
    """Yield Socrata pages until a short page, empty page, or max_rows."""
    offset = 0
    fetched = 0
    while True:
        remaining = None if max_rows is None else max_rows - fetched
        if remaining is not None and remaining <= 0:
            return
        limit = page_size if remaining is None else min(page_size, remaining)
        params = build_query_params(watermark=watermark, limit=limit, offset=offset)
        page = fetch_page(
            session,
            params=params,
            headers=headers,
            timeout_seconds=timeout_seconds,
            sleeper=sleeper,
        )
        if not page:
            return
        yield page
        fetched += len(page)
        if len(page) < limit:
            return
        offset += len(page)


def connect(database: DatabaseConfig) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=database.host,
        port=database.port,
        user=database.user,
        password=database.password,
        dbname=database.dbname,
        row_factory=dict_row,
    )


def ensure_table(conn: psycopg.Connection[Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(CREATE_TABLE_SQL)
    conn.commit()


def fetch_table_watermark(conn: psycopg.Connection[Any]) -> Any:
    with conn.cursor() as cur:
        cur.execute("SELECT MAX(flood_start_time) AS watermark FROM raw.flood_events")
        row = cur.fetchone()
    if not row:
        return None
    return row["watermark"]


def upsert_rows(conn: psycopg.Connection[Any], rows: Sequence[Mapping[str, Any]]) -> int:
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, list(rows))
    conn.commit()
    return len(rows)


def run_extract(
    config: ExtractConfig,
    *,
    session: requests.Session | None = None,
    conn: psycopg.Connection[Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    owns_session = session is None
    owns_conn = conn is None
    session = session or requests.Session()
    conn = conn or connect(config.database)

    rows_fetched = 0
    rows_upserted = 0
    watermark: str | None = None
    try:
        ensure_table(conn)
        table_watermark = None if config.full_refresh or config.since else fetch_table_watermark(conn)
        watermark = resolve_watermark(
            full_refresh=config.full_refresh,
            since=config.since,
            table_watermark=table_watermark,
        )
        LOGGER.info(
            "starting_extract watermark=%s full_refresh=%s since=%s page_size=%s max_rows=%s",
            watermark,
            config.full_refresh,
            config.since,
            config.page_size,
            config.max_rows,
        )
        headers = request_headers(config.socrata_app_token)
        for page in iter_socrata_pages(
            session,
            watermark=watermark,
            page_size=config.page_size,
            headers=headers,
            timeout_seconds=config.timeout_seconds,
            max_rows=config.max_rows,
        ):
            rows_fetched += len(page)
            transformed = transform_records(page)
            rows_upserted += upsert_rows(conn, transformed)
            LOGGER.info(
                "page_complete rows_in_page=%s rows_upserted_in_page=%s rows_fetched=%s",
                len(page),
                len(transformed),
                rows_fetched,
            )
    finally:
        if owns_conn:
            conn.close()
        if owns_session:
            session.close()

    elapsed = time.perf_counter() - started
    summary = {
        "rows_fetched": rows_fetched,
        "rows_upserted": rows_upserted,
        "watermark": watermark,
        "elapsed_seconds": round(elapsed, 3),
    }
    LOGGER.info(
        "extract_complete rows_fetched=%s rows_upserted=%s watermark=%s elapsed_seconds=%.3f",
        rows_fetched,
        rows_upserted,
        watermark,
        elapsed,
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally load NYC FloodNet events from Socrata into raw.flood_events.",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Ignore the table watermark and reload from the start of the dataset.",
    )
    parser.add_argument(
        "--since",
        help="Override the watermark with an ISO timestamp (exclusive lower bound).",
    )
    parser.add_argument(
        "--page-size",
        "--limit",
        dest="page_size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=f"Socrata $limit page size (default: {DEFAULT_PAGE_SIZE}).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Stop after fetching this many rows. Useful for smoke tests.",
    )
    return parser.parse_args(argv)


def build_extract_config(args: argparse.Namespace) -> ExtractConfig:
    if args.page_size <= 0:
        raise ValueError("--page-size/--limit must be a positive integer")
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("--max-rows must be a positive integer")
    token = os.getenv("SOCRATA_APP_TOKEN") or None
    return ExtractConfig(
        database=load_database_config(),
        socrata_app_token=token,
        page_size=args.page_size,
        max_rows=args.max_rows,
        full_refresh=args.full_refresh,
        since=args.since,
    )


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    load_dotenv()
    args = parse_args(argv)
    config = build_extract_config(args)
    run_extract(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
