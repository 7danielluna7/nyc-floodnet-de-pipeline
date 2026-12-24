"""Load weather, tides, and sensor coordinates for CI, with offline fixtures.

The warehouse-integration job must stay green if Open-Meteo or NOAA is slow.
Fixtures cover the FloodNet dates already landed in ``raw.flood_events``.
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.socrata_extract import load_database_config
from ingestion.weather_tides_extract import (
    ALTER_SENSOR_METADATA_SQL,
    CREATE_TABLE_SQL,
    SENSOR_UPSERT_SQL,
    TIDES_UPSERT_SQL,
    WEATHER_UPSERT_SQL,
    ExtractConfig,
    default_end_date,
    parse_iso_date,
    run_extract,
    upsert_rows,
)

LOGGER = logging.getLogger("scripts.ci_load_weather_tides")

FIXTURE_SENSORS = (
    {
        "sensor_id": "BK-hoyt-st-5th-st-007sk0",
        "sensor_name": "BK - Hoyt St/5th St",
        "borough": "Brooklyn",
        "latitude": 40.6801,
        "longitude": -73.9870,
        "tidally_influenced": "No",
        "date_deployed": date(2024, 5, 20),
    },
    {
        "sensor_id": "Q-davenport-ct-2-07znk0",
        "sensor_name": "Q - Davenport Ct 2",
        "borough": "Queens",
        "latitude": 40.7210,
        "longitude": -73.8440,
        "tidally_influenced": "No",
        "date_deployed": date(2024, 5, 21),
    },
    {
        "sensor_id": "MN-example-sensor-ci0001",
        "sensor_name": "MN - Example Sensor",
        "borough": "Manhattan",
        "latitude": 40.7480,
        "longitude": -73.9930,
        "tidally_influenced": "No",
        "date_deployed": date(2024, 5, 22),
    },
)


def _connect() -> psycopg.Connection:
    config = load_database_config()
    return psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
    )


def ensure_tables() -> None:
    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(ALTER_SENSOR_METADATA_SQL)
        conn.commit()


def flood_date_bounds() -> tuple[date, date]:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT MIN(flood_start_time)::date, MAX(flood_start_time)::date
                FROM raw.flood_events
                """
            )
            row = cur.fetchone()
    start = parse_iso_date(row[0]) if row and row[0] else date(2024, 6, 1)
    end = parse_iso_date(row[1]) if row and row[1] else date(2024, 6, 3)
    if start is None:
        start = date(2024, 6, 1)
    if end is None:
        end = date(2024, 6, 3)
    return start - timedelta(days=7), end


def count_rows(table: str) -> int:
    allowed = {
        "raw.nyc_daily_weather",
        "raw.nyc_daily_tides",
        "raw.floodnet_sensor_metadata",
    }
    if table not in allowed:
        raise ValueError(table)
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            row = cur.fetchone()
            return int(row[0]) if row else 0


def seed_offline_fixtures(start: date, end: date) -> dict[str, int]:
    weather_rows = []
    tide_rows = []
    cursor = start
    day_index = 0
    while cursor <= end:
        precip = 12.0 if day_index % 4 == 0 else 0.2
        weather_rows.append(
            {
                "obs_date": cursor,
                "precipitation_sum_mm": precip,
                "rain_sum_mm": precip,
                "precipitation_hours": 4.0 if precip >= 10 else 0.0,
                "wind_speed_10m_max": 18.0 + (day_index % 5),
                "temperature_2m_mean_c": 12.0,
            }
        )
        tide_rows.append(
            {
                "obs_date": cursor,
                "max_tide_ft": 5.2,
                "min_tide_ft": 1.1,
                "tide_range_ft": 4.1,
            }
        )
        cursor += timedelta(days=1)
        day_index += 1

    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(ALTER_SENSOR_METADATA_SQL)
        conn.commit()
        weather_n = upsert_rows(conn, WEATHER_UPSERT_SQL, weather_rows)
        tides_n = upsert_rows(conn, TIDES_UPSERT_SQL, tide_rows)
        sensors_n = upsert_rows(conn, SENSOR_UPSERT_SQL, list(FIXTURE_SENSORS))
    return {"weather": weather_n, "tides": tides_n, "sensors": sensors_n}


def try_live_extract(start: date, end: date) -> bool:
    config = ExtractConfig(
        database=load_database_config(),
        since=start,
        end_date=min(end, default_end_date()),
        full_refresh=False,
    )
    try:
        summary = run_extract(config)
    except Exception:
        LOGGER.exception("weather_tides_live_extract_failed")
        return False
    return int(summary.get("weather_upserted") or 0) > 0 and int(summary.get("tides_upserted") or 0) > 0


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_tables()
    start, end = flood_date_bounds()
    live_ok = try_live_extract(start, end)
    weather_count = count_rows("raw.nyc_daily_weather")
    tides_count = count_rows("raw.nyc_daily_tides")
    sensors_count = count_rows("raw.floodnet_sensor_metadata")
    if not live_ok or weather_count == 0 or tides_count == 0:
        seeded = seed_offline_fixtures(start, end)
        print(
            "loaded_weather_tides source=offline_fixture "
            f"weather={seeded['weather']} tides={seeded['tides']} sensors={seeded['sensors']}"
        )
        return 0
    if sensors_count == 0:
        with _connect() as conn:
            upsert_rows(conn, SENSOR_UPSERT_SQL, list(FIXTURE_SENSORS))
        sensors_count = count_rows("raw.floodnet_sensor_metadata")
    print(
        "loaded_weather_tides source=live "
        f"weather={weather_count} tides={tides_count} sensors={sensors_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
