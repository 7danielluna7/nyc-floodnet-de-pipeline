"""Incremental Open-Meteo weather, NOAA tide, and FloodNet sensor-location loader.

Pulls daily NYC weather from the Open-Meteo Archive API, Battery station
``8518750`` high/low tides from NOAA CO-OPS, and FloodNet sensor coordinates
from NYC Open Data ``kb2e-tjy3``. Rows are upserted into:

- ``raw.nyc_daily_weather`` (PK ``obs_date``)
- ``raw.nyc_daily_tides`` (PK ``obs_date``)
- ``raw.floodnet_sensor_metadata`` (PK ``sensor_id``)

NOAA ``high_low`` requests are chunked by calendar year because the product
rejects ranges longer than 365 days.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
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
    load_database_config,
    optional_text,
)

LOGGER = logging.getLogger("ingestion.weather_tides_extract")

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NOAA_DATAGETTER_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
SENSOR_METADATA_URL = "https://data.cityofnewyork.us/resource/kb2e-tjy3.json"

NYC_LATITUDE = 40.7128
NYC_LONGITUDE = -74.0060
NYC_TIMEZONE = "America/New_York"
WEATHER_DAILY_FIELDS = (
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "temperature_2m_mean",
)

NOAA_STATION_ID = "8518750"
NOAA_PRODUCT = "high_low"
NOAA_DATUM = "MLLW"
NOAA_UNITS = "english"
NOAA_TIME_ZONE = "lst_ldt"
NOAA_FORMAT = "json"
NOAA_MAX_RANGE_DAYS = 365

DEFAULT_SINCE = date(2020, 11, 1)
USER_AGENT = "nyc-floodnet-de-pipeline/1.0 (weather-tides-extract)"

CREATE_TABLE_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.nyc_daily_weather (
    obs_date DATE PRIMARY KEY,
    precipitation_sum_mm DOUBLE PRECISION,
    rain_sum_mm DOUBLE PRECISION,
    precipitation_hours DOUBLE PRECISION,
    wind_speed_10m_max DOUBLE PRECISION,
    temperature_2m_mean_c DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw.nyc_daily_tides (
    obs_date DATE PRIMARY KEY,
    max_tide_ft DOUBLE PRECISION,
    min_tide_ft DOUBLE PRECISION,
    tide_range_ft DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw.floodnet_sensor_metadata (
    sensor_id TEXT PRIMARY KEY,
    sensor_name TEXT,
    borough TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    tidally_influenced TEXT,
    date_deployed DATE,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

# Existing local warehouses created before date_deployed must upgrade in place.
ALTER_SENSOR_METADATA_SQL = """
ALTER TABLE raw.floodnet_sensor_metadata
    ADD COLUMN IF NOT EXISTS date_deployed DATE;
"""

WEATHER_UPSERT_SQL = """
INSERT INTO raw.nyc_daily_weather (
    obs_date,
    precipitation_sum_mm,
    rain_sum_mm,
    precipitation_hours,
    wind_speed_10m_max,
    temperature_2m_mean_c,
    ingested_at
) VALUES (
    %(obs_date)s,
    %(precipitation_sum_mm)s,
    %(rain_sum_mm)s,
    %(precipitation_hours)s,
    %(wind_speed_10m_max)s,
    %(temperature_2m_mean_c)s,
    NOW()
)
ON CONFLICT (obs_date) DO UPDATE SET
    precipitation_sum_mm = EXCLUDED.precipitation_sum_mm,
    rain_sum_mm = EXCLUDED.rain_sum_mm,
    precipitation_hours = EXCLUDED.precipitation_hours,
    wind_speed_10m_max = EXCLUDED.wind_speed_10m_max,
    temperature_2m_mean_c = EXCLUDED.temperature_2m_mean_c,
    ingested_at = NOW();
"""

TIDES_UPSERT_SQL = """
INSERT INTO raw.nyc_daily_tides (
    obs_date,
    max_tide_ft,
    min_tide_ft,
    tide_range_ft,
    ingested_at
) VALUES (
    %(obs_date)s,
    %(max_tide_ft)s,
    %(min_tide_ft)s,
    %(tide_range_ft)s,
    NOW()
)
ON CONFLICT (obs_date) DO UPDATE SET
    max_tide_ft = EXCLUDED.max_tide_ft,
    min_tide_ft = EXCLUDED.min_tide_ft,
    tide_range_ft = EXCLUDED.tide_range_ft,
    ingested_at = NOW();
"""

SENSOR_UPSERT_SQL = """
INSERT INTO raw.floodnet_sensor_metadata (
    sensor_id,
    sensor_name,
    borough,
    latitude,
    longitude,
    tidally_influenced,
    date_deployed,
    ingested_at
) VALUES (
    %(sensor_id)s,
    %(sensor_name)s,
    %(borough)s,
    %(latitude)s,
    %(longitude)s,
    %(tidally_influenced)s,
    %(date_deployed)s,
    NOW()
)
ON CONFLICT (sensor_id) DO UPDATE SET
    sensor_name = EXCLUDED.sensor_name,
    borough = EXCLUDED.borough,
    latitude = EXCLUDED.latitude,
    longitude = EXCLUDED.longitude,
    tidally_influenced = EXCLUDED.tidally_influenced,
    date_deployed = EXCLUDED.date_deployed,
    ingested_at = NOW();
"""


@dataclass(frozen=True)
class ExtractConfig:
    database: DatabaseConfig
    since: date | None
    end_date: date
    full_refresh: bool
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS
    skip_sensor_metadata: bool = False


def configure_logging() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def parse_iso_date(value: Any) -> date | None:
    """Parse YYYY-MM-DD or ISO timestamps into a date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        LOGGER.warning("unparseable_date value=%r", value)
        return None


def parse_float(value: Any) -> float | None:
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


def default_end_date(today: date | None = None) -> date:
    """Archive APIs typically lag by a day; default to yesterday."""
    current = today or date.today()
    return current - timedelta(days=1)


def resolve_start_date(
    *,
    full_refresh: bool,
    since: date | None,
    weather_watermark: date | None,
    tides_watermark: date | None,
    default_since: date = DEFAULT_SINCE,
) -> date:
    """Resolve the inclusive start date for this extract.

    ``--since`` wins. ``--full-refresh`` ignores table watermarks. Otherwise the
    extract restarts at the earliest of the weather/tide ``MAX(obs_date)``
    values so a partial last day is refreshed. Empty tables fall back to
    ``2020-11-01``.
    """
    if since is not None:
        return since
    if full_refresh:
        return default_since
    watermarks = [value for value in (weather_watermark, tides_watermark) if value]
    if not watermarks:
        return default_since
    return min(watermarks)


def iter_year_chunks(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Yield inclusive chunks of at most ``NOAA_MAX_RANGE_DAYS`` covering ``[start, end]``.

    Calendar-year chunks are preferred, but leap years contain 366 days and NOAA
    ``high_low`` rejects ranges longer than 365 days, so a year is split when needed.
    """
    if start > end:
        return
    cursor = start
    while cursor <= end:
        year_end = date(cursor.year, 12, 31)
        max_end = cursor + timedelta(days=NOAA_MAX_RANGE_DAYS - 1)
        chunk_end = min(year_end, max_end, end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def noaa_chunk_is_within_limit(start: date, end: date) -> bool:
    return (end - start).days + 1 <= NOAA_MAX_RANGE_DAYS


def build_open_meteo_params(start: date, end: date) -> dict[str, str | float]:
    return {
        "latitude": NYC_LATITUDE,
        "longitude": NYC_LONGITUDE,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(WEATHER_DAILY_FIELDS),
        "timezone": NYC_TIMEZONE,
    }


def build_noaa_params(start: date, end: date) -> dict[str, str]:
    return {
        "station": NOAA_STATION_ID,
        "product": NOAA_PRODUCT,
        "datum": NOAA_DATUM,
        "units": NOAA_UNITS,
        "time_zone": NOAA_TIME_ZONE,
        "format": NOAA_FORMAT,
        "begin_date": start.strftime("%Y%m%d"),
        "end_date": end.strftime("%Y%m%d"),
        "application": "nyc-floodnet-de-pipeline",
    }


def parse_open_meteo_daily(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map a verified Open-Meteo archive payload onto daily weather rows.

    Live schema (2024-01-01 sample):
    ``daily.time``, ``daily.precipitation_sum``, ``daily.rain_sum``,
    ``daily.precipitation_hours``, ``daily.wind_speed_10m_max``,
    ``daily.temperature_2m_mean``.
    """
    daily = payload.get("daily")
    if not isinstance(daily, Mapping):
        raise ValueError("Open-Meteo response missing daily object")
    times = daily.get("time")
    if not isinstance(times, list):
        raise ValueError("Open-Meteo daily.time was not a list")

    def series(name: str) -> list[Any]:
        values = daily.get(name)
        if values is None:
            return [None] * len(times)
        if not isinstance(values, list):
            raise ValueError(f"Open-Meteo daily.{name} was not a list")
        return values

    precip = series("precipitation_sum")
    rain = series("rain_sum")
    hours = series("precipitation_hours")
    wind = series("wind_speed_10m_max")
    temp = series("temperature_2m_mean")

    rows: list[dict[str, Any]] = []
    for index, raw_day in enumerate(times):
        obs_date = parse_iso_date(raw_day)
        if obs_date is None:
            LOGGER.warning("skipping_weather_row invalid_date value=%r", raw_day)
            continue
        rows.append(
            {
                "obs_date": obs_date,
                "precipitation_sum_mm": parse_float(
                    precip[index] if index < len(precip) else None
                ),
                "rain_sum_mm": parse_float(rain[index] if index < len(rain) else None),
                "precipitation_hours": parse_float(
                    hours[index] if index < len(hours) else None
                ),
                "wind_speed_10m_max": parse_float(
                    wind[index] if index < len(wind) else None
                ),
                "temperature_2m_mean_c": parse_float(
                    temp[index] if index < len(temp) else None
                ),
            }
        )
    return rows


def parse_noaa_high_low(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Aggregate verified NOAA high/low observations into daily tide rows.

    Live schema (The Battery, 2024-01-01):
    ``data[].t`` timestamp, ``data[].v`` water level, ``data[].ty`` tide type
    (``H``/``HH``/``L``/``LL``, sometimes space-padded).
    """
    if "error" in payload:
        error = payload.get("error")
        message = error.get("message") if isinstance(error, Mapping) else error
        raise ValueError(f"NOAA API error: {message}")
    observations = payload.get("data")
    if observations is None:
        return []
    if not isinstance(observations, list):
        raise ValueError("NOAA response data was not a list")

    by_date: dict[date, list[float]] = {}
    for item in observations:
        if not isinstance(item, Mapping):
            continue
        obs_date = parse_iso_date(item.get("t"))
        level = parse_float(item.get("v"))
        if obs_date is None or level is None:
            LOGGER.warning("skipping_tide_obs t=%r v=%r", item.get("t"), item.get("v"))
            continue
        by_date.setdefault(obs_date, []).append(level)

    rows: list[dict[str, Any]] = []
    for obs_date in sorted(by_date):
        levels = by_date[obs_date]
        max_tide = max(levels)
        min_tide = min(levels)
        rows.append(
            {
                "obs_date": obs_date,
                "max_tide_ft": max_tide,
                "min_tide_ft": min_tide,
                "tide_range_ft": max_tide - min_tide,
            }
        )
    return rows


def parse_sensor_deployed_date(record: Mapping[str, Any]) -> date | None:
    """Read the live kb2e-tjy3 install date.

    The 2026-12-24 schema check found ``date_installed`` on every metadata row
    (for example ``2024-06-06T00:00:00.000``). ``date_deployed`` is accepted as
    an alias if NYC Open Data later renames the field.
    """
    return parse_iso_date(record.get("date_installed") or record.get("date_deployed"))


def transform_sensor_metadata_record(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Map one kb2e-tjy3 JSON object onto raw.floodnet_sensor_metadata."""
    sensor_id = optional_text(record.get("sensor_id"))
    if not sensor_id:
        LOGGER.warning("skipping_sensor_metadata missing_sensor_id")
        return None
    return {
        "sensor_id": sensor_id,
        "sensor_name": optional_text(record.get("sensor_name")),
        "borough": optional_text(record.get("borough")),
        "latitude": parse_float(record.get("latitude")),
        "longitude": parse_float(record.get("longitude")),
        "tidally_influenced": optional_text(record.get("tidally_influenced")),
        "date_deployed": parse_sensor_deployed_date(record),
    }


def transform_sensor_metadata_records(
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        transformed = transform_sensor_metadata_record(record)
        if transformed is not None:
            rows.append(transformed)
    return rows


def request_headers() -> dict[str, str]:
    return {"Accept": "application/json", "User-Agent": USER_AGENT}


def _retry_delay_seconds(attempt: int, response: requests.Response | None) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 0.0)
            except ValueError:
                pass
    return INITIAL_BACKOFF_SECONDS * (2**attempt)


def fetch_json(
    session: requests.Session,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    sleeper: Any = time.sleep,
) -> Any:
    """GET JSON with retries for transient 429/5xx and network errors."""
    last_error: Exception | None = None
    headers = request_headers()
    for attempt in range(MAX_RETRIES):
        response: requests.Response | None = None
        try:
            response = session.get(
                url,
                params=dict(params or {}),
                headers=headers,
                timeout=timeout_seconds,
            )
            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = _retry_delay_seconds(attempt, response)
                LOGGER.warning(
                    "retryable_http url=%s status=%s attempt=%s delay_seconds=%.2f",
                    url,
                    response.status_code,
                    attempt + 1,
                    delay,
                )
                sleeper(delay)
                continue
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            delay = _retry_delay_seconds(attempt, response)
            LOGGER.warning(
                "retryable_network url=%s error=%s attempt=%s delay_seconds=%.2f",
                url,
                exc,
                attempt + 1,
                delay,
            )
            sleeper(delay)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"HTTP request failed after {MAX_RETRIES} attempts for url={url}")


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
        cur.execute(CREATE_TABLE_SQL)
        cur.execute(ALTER_SENSOR_METADATA_SQL)
    conn.commit()


def fetch_table_watermark(conn: psycopg.Connection[Any], table: str) -> date | None:
    allowed = {
        "raw.nyc_daily_weather": "obs_date",
        "raw.nyc_daily_tides": "obs_date",
    }
    if table not in allowed:
        raise ValueError(f"unsupported watermark table {table}")
    with conn.cursor() as cur:
        cur.execute(f"SELECT MAX(obs_date) AS watermark FROM {table}")
        row = cur.fetchone()
    if not row:
        return None
    return parse_iso_date(row["watermark"])


def upsert_rows(
    conn: psycopg.Connection[Any],
    sql: str,
    rows: Sequence[Mapping[str, Any]],
) -> int:
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(sql, list(rows))
    conn.commit()
    return len(rows)


def fetch_weather_rows(
    session: requests.Session,
    *,
    start: date,
    end: date,
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    sleeper: Any = time.sleep,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk_start, chunk_end in iter_year_chunks(start, end):
        payload = fetch_json(
            session,
            OPEN_METEO_ARCHIVE_URL,
            params=build_open_meteo_params(chunk_start, chunk_end),
            timeout_seconds=timeout_seconds,
            sleeper=sleeper,
        )
        if not isinstance(payload, Mapping):
            raise ValueError("Open-Meteo response was not a JSON object")
        chunk_rows = parse_open_meteo_daily(payload)
        LOGGER.info(
            "weather_chunk_complete start=%s end=%s rows=%s",
            chunk_start,
            chunk_end,
            len(chunk_rows),
        )
        rows.extend(chunk_rows)
    return rows


def fetch_tide_rows(
    session: requests.Session,
    *,
    start: date,
    end: date,
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    sleeper: Any = time.sleep,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk_start, chunk_end in iter_year_chunks(start, end):
        if not noaa_chunk_is_within_limit(chunk_start, chunk_end):
            raise ValueError(
                f"NOAA chunk {chunk_start}..{chunk_end} exceeds {NOAA_MAX_RANGE_DAYS} days"
            )
        payload = fetch_json(
            session,
            NOAA_DATAGETTER_URL,
            params=build_noaa_params(chunk_start, chunk_end),
            timeout_seconds=timeout_seconds,
            sleeper=sleeper,
        )
        if not isinstance(payload, Mapping):
            raise ValueError("NOAA response was not a JSON object")
        chunk_rows = parse_noaa_high_low(payload)
        LOGGER.info(
            "tides_chunk_complete start=%s end=%s rows=%s",
            chunk_start,
            chunk_end,
            len(chunk_rows),
        )
        rows.extend(chunk_rows)
    return rows


def fetch_sensor_metadata_rows(
    session: requests.Session,
    *,
    timeout_seconds: float = HTTP_TIMEOUT_SECONDS,
    sleeper: Any = time.sleep,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        payload = fetch_json(
            session,
            SENSOR_METADATA_URL,
            params={
                "$limit": page_size,
                "$offset": offset,
                "$order": "sensor_id ASC",
            },
            timeout_seconds=timeout_seconds,
            sleeper=sleeper,
        )
        if not isinstance(payload, list):
            raise ValueError("FloodNet sensor metadata response was not a JSON array")
        if not payload:
            break
        rows.extend(transform_sensor_metadata_records(payload))
        if len(payload) < page_size:
            break
        offset += len(payload)
    return rows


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

    weather_upserted = 0
    tides_upserted = 0
    sensors_upserted = 0
    start = config.since or DEFAULT_SINCE
    try:
        ensure_tables(conn)
        weather_watermark = None
        tides_watermark = None
        if not config.full_refresh and config.since is None:
            weather_watermark = fetch_table_watermark(conn, "raw.nyc_daily_weather")
            tides_watermark = fetch_table_watermark(conn, "raw.nyc_daily_tides")
        start = resolve_start_date(
            full_refresh=config.full_refresh,
            since=config.since,
            weather_watermark=weather_watermark,
            tides_watermark=tides_watermark,
        )
        LOGGER.info(
            "starting_extract start=%s end=%s full_refresh=%s since=%s "
            "weather_watermark=%s tides_watermark=%s",
            start,
            config.end_date,
            config.full_refresh,
            config.since,
            weather_watermark,
            tides_watermark,
        )
        if start <= config.end_date:
            weather_rows = fetch_weather_rows(
                session,
                start=start,
                end=config.end_date,
                timeout_seconds=config.timeout_seconds,
            )
            weather_upserted = upsert_rows(conn, WEATHER_UPSERT_SQL, weather_rows)
            tide_rows = fetch_tide_rows(
                session,
                start=start,
                end=config.end_date,
                timeout_seconds=config.timeout_seconds,
            )
            tides_upserted = upsert_rows(conn, TIDES_UPSERT_SQL, tide_rows)
        else:
            LOGGER.info("skipping_weather_tides start_after_end start=%s end=%s", start, config.end_date)

        if not config.skip_sensor_metadata:
            try:
                sensor_rows = fetch_sensor_metadata_rows(
                    session,
                    timeout_seconds=config.timeout_seconds,
                )
                sensors_upserted = upsert_rows(conn, SENSOR_UPSERT_SQL, sensor_rows)
            except Exception:
                LOGGER.exception("sensor_metadata_extract_failed")
    finally:
        if owns_conn:
            conn.close()
        if owns_session:
            session.close()

    elapsed = time.perf_counter() - started
    summary = {
        "start_date": start.isoformat(),
        "end_date": config.end_date.isoformat(),
        "weather_upserted": weather_upserted,
        "tides_upserted": tides_upserted,
        "sensors_upserted": sensors_upserted,
        "elapsed_seconds": round(elapsed, 3),
    }
    LOGGER.info(
        "extract_complete start=%s end=%s weather_upserted=%s tides_upserted=%s "
        "sensors_upserted=%s elapsed_seconds=%.3f",
        start,
        config.end_date,
        weather_upserted,
        tides_upserted,
        sensors_upserted,
        elapsed,
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Incrementally load NYC daily weather, Battery tides, and FloodNet "
            "sensor coordinates into the raw warehouse schema."
        ),
    )
    parser.add_argument(
        "--since",
        default=None,
        help=(
            "Inclusive start date YYYY-MM-DD. Defaults to 2020-11-01 on a full "
            "refresh or empty tables."
        ),
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive end date YYYY-MM-DD. Defaults to yesterday.",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Ignore table watermarks and reload from --since or 2020-11-01.",
    )
    parser.add_argument(
        "--skip-sensor-metadata",
        action="store_true",
        help="Skip the FloodNet sensor metadata pull.",
    )
    return parser.parse_args(argv)


def build_extract_config(args: argparse.Namespace) -> ExtractConfig:
    since = parse_iso_date(args.since) if args.since else None
    if args.since and since is None:
        raise ValueError("--since must be an ISO date YYYY-MM-DD")
    end_date = parse_iso_date(args.end_date) if args.end_date else default_end_date()
    if args.end_date and end_date is None:
        raise ValueError("--end-date must be an ISO date YYYY-MM-DD")
    if end_date is None:
        raise ValueError("could not resolve --end-date")
    if since is not None and since > end_date:
        raise ValueError("--since must be on or before --end-date")
    return ExtractConfig(
        database=load_database_config(),
        since=since,
        end_date=end_date,
        full_refresh=args.full_refresh,
        skip_sensor_metadata=args.skip_sensor_metadata,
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
