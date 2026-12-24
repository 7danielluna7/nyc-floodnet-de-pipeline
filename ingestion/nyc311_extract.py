"""Incremental Socrata extractor for NYC 311 DEP drainage / catch-basin tickets.

Pulls ``erm2-nwe9`` from NYC Open Data, filtered server-side to
``agency='DEP'`` and ``complaint_type='Sewer'``, and upserts typed rows into
``raw.nyc311_drainage_requests``.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Sequence

import psycopg
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

from ingestion.socrata_extract import (
    HTTP_TIMEOUT_SECONDS,
    INITIAL_BACKOFF_SECONDS,
    MAX_RETRIES,
    RETRYABLE_STATUS_CODES,
    DatabaseConfig,
    format_socrata_timestamp,
    load_database_config,
    optional_text,
    parse_timestamp,
    request_headers,
)

LOGGER = logging.getLogger("ingestion.nyc311_extract")

SOCRATA_DATASET_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
DEFAULT_PAGE_SIZE = 1000
DEFAULT_LOOKBACK = "2020-10-01T00:00:00.000"
DEFAULT_START = DEFAULT_LOOKBACK
AGENCY_FILTER = "DEP"
COMPLAINT_TYPE_FILTER = "Sewer"

CREATE_TABLE_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.nyc311_drainage_requests (
    unique_key TEXT PRIMARY KEY,
    created_date TIMESTAMP NOT NULL,
    closed_date TIMESTAMP,
    agency TEXT NOT NULL,
    complaint_type TEXT,
    descriptor TEXT,
    borough TEXT,
    incident_zip TEXT,
    incident_address TEXT,
    street_name TEXT,
    cross_street_1 TEXT,
    cross_street_2 TEXT,
    status TEXT,
    resolution_description TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS nyc311_drainage_requests_created_date_idx
    ON raw.nyc311_drainage_requests (created_date);

CREATE INDEX IF NOT EXISTS nyc311_drainage_requests_borough_zip_idx
    ON raw.nyc311_drainage_requests (borough, incident_zip);

CREATE INDEX IF NOT EXISTS nyc311_drainage_requests_lat_lon_idx
    ON raw.nyc311_drainage_requests (latitude, longitude);
"""

UPSERT_SQL = """
INSERT INTO raw.nyc311_drainage_requests (
    unique_key,
    created_date,
    closed_date,
    agency,
    complaint_type,
    descriptor,
    borough,
    incident_zip,
    incident_address,
    street_name,
    cross_street_1,
    cross_street_2,
    status,
    resolution_description,
    latitude,
    longitude,
    ingested_at
) VALUES (
    %(unique_key)s,
    %(created_date)s,
    %(closed_date)s,
    %(agency)s,
    %(complaint_type)s,
    %(descriptor)s,
    %(borough)s,
    %(incident_zip)s,
    %(incident_address)s,
    %(street_name)s,
    %(cross_street_1)s,
    %(cross_street_2)s,
    %(status)s,
    %(resolution_description)s,
    %(latitude)s,
    %(longitude)s,
    NOW()
)
ON CONFLICT (unique_key) DO UPDATE SET
    created_date = EXCLUDED.created_date,
    closed_date = EXCLUDED.closed_date,
    agency = EXCLUDED.agency,
    complaint_type = EXCLUDED.complaint_type,
    descriptor = EXCLUDED.descriptor,
    borough = EXCLUDED.borough,
    incident_zip = EXCLUDED.incident_zip,
    incident_address = EXCLUDED.incident_address,
    street_name = EXCLUDED.street_name,
    cross_street_1 = EXCLUDED.cross_street_1,
    cross_street_2 = EXCLUDED.cross_street_2,
    status = EXCLUDED.status,
    resolution_description = EXCLUDED.resolution_description,
    latitude = EXCLUDED.latitude,
    longitude = EXCLUDED.longitude,
    ingested_at = NOW();
"""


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


def parse_float(value: Any) -> float | None:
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
        LOGGER.warning("unparseable_float value=%r", value)
        return None


def transform_311_record(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Map one erm2-nwe9 JSON object onto raw.nyc311_drainage_requests."""
    unique_key = optional_text(record.get("unique_key"))
    created_raw = optional_text(record.get("created_date"))
    if not unique_key or not created_raw:
        LOGGER.warning(
            "skipping_record missing_identity unique_key=%r created_date=%r",
            record.get("unique_key"),
            record.get("created_date"),
        )
        return None

    created_date = parse_timestamp(created_raw)
    if created_date is None:
        LOGGER.warning(
            "skipping_record invalid_created_date unique_key=%s value=%r",
            unique_key,
            created_raw,
        )
        return None

    agency = optional_text(record.get("agency"))
    if not agency:
        LOGGER.warning("skipping_record missing_agency unique_key=%s", unique_key)
        return None

    return {
        "unique_key": unique_key,
        "created_date": created_date,
        "closed_date": parse_timestamp(record.get("closed_date")),
        "agency": agency,
        "complaint_type": optional_text(record.get("complaint_type")),
        "descriptor": optional_text(record.get("descriptor")),
        "borough": optional_text(record.get("borough")),
        "incident_zip": optional_text(record.get("incident_zip")),
        "incident_address": optional_text(record.get("incident_address")),
        "street_name": optional_text(record.get("street_name")),
        "cross_street_1": optional_text(record.get("cross_street_1")),
        "cross_street_2": optional_text(record.get("cross_street_2")),
        "status": optional_text(record.get("status")),
        "resolution_description": optional_text(record.get("resolution_description")),
        "latitude": parse_float(record.get("latitude")),
        "longitude": parse_float(record.get("longitude")),
    }


def transform_311_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        transformed = transform_311_record(record)
        if transformed is not None:
            rows.append(transformed)
    return rows


def _escape_soql_literal(value: str) -> str:
    return value.replace("'", "''")


def build_311_query_params(
    *,
    watermark: str | None,
    limit: int,
    offset: int = 0,
    inclusive_start: bool = False,
    cursor_created: str | None = None,
    cursor_key: str | None = None,
) -> dict[str, str | int]:
    """Build Socrata SODA query parameters for one DEP Sewer page.

    Full historical pulls use keyset pagination on ``(created_date, unique_key)``
    so deep ``$offset`` scans are unnecessary. ``offset`` is retained for
    compatibility with older callers and smoke tests.
    """
    where = f"agency='{AGENCY_FILTER}' AND complaint_type='{COMPLAINT_TYPE_FILTER}'"
    if cursor_created and cursor_key:
        created_literal = _escape_soql_literal(cursor_created)
        key_literal = _escape_soql_literal(cursor_key)
        where = (
            f"{where} AND (created_date > '{created_literal}' OR "
            f"(created_date = '{created_literal}' AND unique_key > '{key_literal}'))"
        )
    elif watermark:
        operator = ">=" if inclusive_start else ">"
        where = f"{where} AND created_date {operator} '{_escape_soql_literal(watermark)}'"
    params: dict[str, str | int] = {
        "$limit": limit,
        "$order": "created_date ASC, unique_key ASC",
        "$where": where,
    }
    if not (cursor_created and cursor_key):
        params["$offset"] = offset
    return params


def resolve_311_watermark(
    *,
    full_refresh: bool,
    since: str | None,
    table_watermark: Any,
) -> str | None:
    """Resolve the created_date lower bound for this extract.

    ``--since`` and incremental table watermarks stay exclusive. An empty table
    or ``--full-refresh`` starts at the inclusive historical floor
    ``2020-10-01``.
    """
    if since:
        return format_socrata_timestamp(since)
    if full_refresh:
        return DEFAULT_LOOKBACK
    formatted = format_socrata_timestamp(table_watermark)
    if formatted:
        return formatted
    return DEFAULT_LOOKBACK


def resolve_311_inclusive_start(
    *,
    full_refresh: bool,
    since: str | None,
    table_watermark: Any,
) -> bool:
    """Default and full-refresh historical pulls include 2020-10-01 itself."""
    if since:
        return False
    if full_refresh:
        return True
    return format_socrata_timestamp(table_watermark) is None


def page_cursor(page: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
    """Return the keyset cursor for the last row of a Socrata page."""
    if not page:
        return None
    last = page[-1]
    created = format_socrata_timestamp(last.get("created_date"))
    unique_key = optional_text(last.get("unique_key"))
    if not created or not unique_key:
        return None
    return created, unique_key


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


def iter_311_pages(
    session: requests.Session,
    *,
    watermark: str | None,
    page_size: int,
    headers: Mapping[str, str],
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    max_rows: int | None = None,
    sleeper: Any = time.sleep,
    inclusive_start: bool = False,
) -> Iterator[list[dict[str, Any]]]:
    """Yield Socrata pages until a short page, empty page, or max_rows.

    After the first page, pagination advances with a ``(created_date, unique_key)``
    keyset cursor. Offset is used only when a page cannot provide that cursor.
    """
    offset = 0
    fetched = 0
    cursor_created: str | None = None
    cursor_key: str | None = None
    while True:
        remaining = None if max_rows is None else max_rows - fetched
        if remaining is not None and remaining <= 0:
            return
        limit = page_size if remaining is None else min(page_size, remaining)
        params = build_311_query_params(
            watermark=watermark,
            limit=limit,
            offset=offset,
            inclusive_start=inclusive_start,
            cursor_created=cursor_created,
            cursor_key=cursor_key,
        )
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
        cursor = page_cursor(page)
        if cursor is None:
            offset += len(page)
            cursor_created = None
            cursor_key = None
            continue
        cursor_created, cursor_key = cursor
        offset = 0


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
        cur.execute(
            "SELECT MAX(created_date) AS watermark FROM raw.nyc311_drainage_requests"
        )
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
        table_watermark = (
            None if config.full_refresh or config.since else fetch_table_watermark(conn)
        )
        watermark = resolve_311_watermark(
            full_refresh=config.full_refresh,
            since=config.since,
            table_watermark=table_watermark,
        )
        inclusive_start = resolve_311_inclusive_start(
            full_refresh=config.full_refresh,
            since=config.since,
            table_watermark=table_watermark,
        )
        LOGGER.info(
            "starting_extract watermark=%s inclusive_start=%s full_refresh=%s since=%s page_size=%s max_rows=%s",
            watermark,
            inclusive_start,
            config.full_refresh,
            config.since,
            config.page_size,
            config.max_rows,
        )
        headers = request_headers(config.socrata_app_token)
        for page in iter_311_pages(
            session,
            watermark=watermark,
            page_size=config.page_size,
            headers=headers,
            timeout_seconds=config.timeout_seconds,
            max_rows=config.max_rows,
            inclusive_start=inclusive_start,
        ):
            rows_fetched += len(page)
            transformed = transform_311_records(page)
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
        description=(
            "Incrementally load NYC 311 DEP Sewer tickets from Socrata "
            "into raw.nyc311_drainage_requests."
        ),
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Ignore the table watermark and reload from the inclusive 2020-10-01 historical floor.",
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
