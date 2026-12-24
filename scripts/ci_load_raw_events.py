"""Load a bounded Socrata smoke sample, or seed offline fixtures if the API is down.

CI must stay green when NYC Open Data is temporarily unavailable. The fallback
rows are deterministic and include profile arrays so unnesting and dbt can run.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.socrata_extract import (
    CREATE_TABLE_SQL,
    ExtractConfig,
    load_database_config,
    make_event_id,
    run_extract,
)

LOGGER = logging.getLogger("scripts.ci_load_raw_events")

SMOKE_PAGE_SIZE = 25
SMOKE_MAX_ROWS = 25

FIXTURE_EVENTS = (
    {
        "sensor_name": "BK - Hoyt St/5th St",
        "sensor_id": "BK-hoyt-st-5th-st-007sk0",
        "flood_start_time": datetime(2024, 6, 1, 1, 41, 17),
        "flood_end_time": datetime(2024, 6, 1, 3, 10, 0),
        "max_depth_inches": 3.58,
        "onset_time_mins": 12.0,
        "drain_time_mins": 40.0,
        "duration_mins": 88.7,
        "duration_above_4_inches_mins": 0.0,
        "duration_above_12_inches_mins": 0.0,
        "duration_above_24_inches_mins": 0.0,
        "flood_profile_depth_inches": "[0.00, 2.01, 3.58, 1.20]",
        "flood_profile_time_secs": "[0, 60, 120, 180]",
    },
    {
        "sensor_name": "Q - Davenport Ct 2",
        "sensor_id": "Q-davenport-ct-2-07znk0",
        "flood_start_time": datetime(2024, 6, 2, 4, 15, 0),
        "flood_end_time": datetime(2024, 6, 2, 8, 0, 0),
        "max_depth_inches": 11.20,
        "onset_time_mins": 20.0,
        "drain_time_mins": 180.0,
        "duration_mins": 225.0,
        "duration_above_4_inches_mins": 90.0,
        "duration_above_12_inches_mins": 0.0,
        "duration_above_24_inches_mins": 0.0,
        "flood_profile_depth_inches": "[0.50, 4.25, 11.20, 6.00, 1.10]",
        "flood_profile_time_secs": "[0, 60, 120, 180, 240]",
    },
    {
        "sensor_name": "MN - Example Sensor",
        "sensor_id": "MN-example-sensor-ci0001",
        "flood_start_time": datetime(2024, 6, 3, 9, 0, 0),
        "flood_end_time": datetime(2024, 6, 3, 10, 30, 0),
        "max_depth_inches": 6.40,
        "onset_time_mins": 8.0,
        "drain_time_mins": 55.0,
        "duration_mins": 90.0,
        "duration_above_4_inches_mins": 30.0,
        "duration_above_12_inches_mins": 0.0,
        "duration_above_24_inches_mins": 0.0,
        "flood_profile_depth_inches": "[0.00, 3.10, 6.40, 2.00]",
        "flood_profile_time_secs": "[0, 60, 120, 180]",
    },
)

INSERT_SQL = """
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
    flood_profile_time_secs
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
    %(flood_profile_time_secs)s
)
ON CONFLICT (event_id) DO UPDATE SET
    sensor_name = EXCLUDED.sensor_name,
    max_depth_inches = EXCLUDED.max_depth_inches,
    flood_profile_depth_inches = EXCLUDED.flood_profile_depth_inches,
    flood_profile_time_secs = EXCLUDED.flood_profile_time_secs,
    ingested_at = NOW()
"""


def _connect() -> psycopg.Connection:
    config = load_database_config()
    return psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
    )


def count_events() -> int:
    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM raw.flood_events")
            row = cur.fetchone()
            return int(row[0]) if row else 0


def seed_offline_fixtures() -> int:
    rows = []
    for event in FIXTURE_EVENTS:
        start = event["flood_start_time"]
        start_text = start.isoformat(sep="T")
        payload = dict(event)
        payload["event_id"] = make_event_id(event["sensor_id"], start_text)
        rows.append(payload)

    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, rows)
        conn.commit()
    return len(rows)


def try_socrata_smoke() -> bool:
    token = os.getenv("SOCRATA_APP_TOKEN") or None
    config = ExtractConfig(
        database=load_database_config(),
        socrata_app_token=token,
        page_size=SMOKE_PAGE_SIZE,
        max_rows=SMOKE_MAX_ROWS,
        full_refresh=True,
        since=None,
    )
    try:
        summary = run_extract(config)
    except Exception:
        LOGGER.exception("socrata_smoke_failed")
        return False
    return int(summary.get("rows_upserted") or 0) > 0


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if try_socrata_smoke() and count_events() > 0:
        print(f"loaded_raw_events source=socrata rows={count_events()}")
        return 0

    seeded = seed_offline_fixtures()
    print(f"loaded_raw_events source=offline_fixture rows={seeded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
