"""Fail CI if warehouse primary keys are duplicated after incremental dbt runs."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.socrata_extract import load_database_config

CHECKS = (
    (
        "raw.flood_events",
        """
        SELECT COUNT(*) FROM (
            SELECT event_id
            FROM raw.flood_events
            GROUP BY event_id
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "raw.flood_readings",
        """
        SELECT COUNT(*) FROM (
            SELECT event_id, reading_offset_secs
            FROM raw.flood_readings
            GROUP BY event_id, reading_offset_secs
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "marts.fct_flood_events",
        """
        SELECT COUNT(*) FROM (
            SELECT event_id
            FROM marts.fct_flood_events
            GROUP BY event_id
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "marts.fct_flood_readings",
        """
        SELECT COUNT(*) FROM (
            SELECT reading_key
            FROM marts.fct_flood_readings
            GROUP BY reading_key
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "raw.nyc311_drainage_requests",
        """
        SELECT COUNT(*) FROM (
            SELECT unique_key
            FROM raw.nyc311_drainage_requests
            GROUP BY unique_key
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "marts.mart_temporary_fix_hotspots",
        """
        SELECT COUNT(*) FROM (
            SELECT normalized_location_key
            FROM marts.mart_temporary_fix_hotspots
            GROUP BY normalized_location_key
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "raw.nyc_daily_weather",
        """
        SELECT COUNT(*) FROM (
            SELECT obs_date
            FROM raw.nyc_daily_weather
            GROUP BY obs_date
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "raw.nyc_daily_tides",
        """
        SELECT COUNT(*) FROM (
            SELECT obs_date
            FROM raw.nyc_daily_tides
            GROUP BY obs_date
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
    (
        "marts.mart_ml_flood_features",
        """
        SELECT COUNT(*) FROM (
            SELECT sensor_id, obs_date
            FROM marts.mart_ml_flood_features
            GROUP BY sensor_id, obs_date
            HAVING COUNT(*) > 1
        ) dupes
        """,
    ),
)


def main() -> int:
    load_dotenv()
    config = load_database_config()
    failures: list[str] = []
    with psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
    ) as conn:
        with conn.cursor() as cur:
            for name, sql in CHECKS:
                cur.execute(sql)
                duplicate_groups = int(cur.fetchone()[0])
                print(f"duplicate_key_groups table={name} count={duplicate_groups}")
                if duplicate_groups != 0:
                    failures.append(name)

            cur.execute("SELECT COUNT(*) FROM raw.flood_events")
            events = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM raw.flood_readings")
            readings = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM marts.mart_sensor_vulnerability")
            sensors = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM raw.nyc311_drainage_requests")
            tickets = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM marts.mart_temporary_fix_hotspots")
            hotspots = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM marts.mart_borough_flood_vs_311")
            boroughs = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM raw.nyc_daily_weather")
            weather = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM raw.nyc_daily_tides")
            tides = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM marts.mart_ml_flood_features")
            ml_features = int(cur.fetchone()[0])
            print(
                "warehouse_counts "
                f"raw_events={events} raw_readings={readings} mart_sensors={sensors} "
                f"nyc311_tickets={tickets} temporary_fix_hotspots={hotspots} "
                f"borough_flood_vs_311={boroughs} weather={weather} tides={tides} "
                f"ml_features={ml_features}"
            )
            if (
                events <= 0
                or readings <= 0
                or sensors <= 0
                or tickets <= 0
                or hotspots <= 0
                or boroughs <= 0
                or weather <= 0
                or tides <= 0
                or ml_features <= 0
            ):
                failures.append("empty_warehouse_tables")

    if failures:
        raise SystemExit(f"duplicate or empty warehouse checks failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
