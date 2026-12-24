"""Load a bounded NYC 311 smoke sample, or seed offline fixtures if the API is down.

CI must stay green when NYC Open Data is temporarily unavailable. The fallback
rows are deterministic and include repeat-after-close tickets so
``mart_temporary_fix_hotspots`` is non-empty even offline.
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

from ingestion.nyc311_extract import (
    CREATE_TABLE_SQL,
    ExtractConfig,
    load_database_config,
    run_extract,
)

LOGGER = logging.getLogger("scripts.ci_load_nyc311")

SMOKE_PAGE_SIZE = 1000
SMOKE_MAX_ROWS = 2000
SMOKE_SINCE = "2024-01-01T00:00:00.000"

# Repeat-after-close tickets at two Brooklyn/Queens addresses, plus one
# unmatched single ticket that should not appear in the hotspot mart.
FIXTURE_TICKETS = (
    {
        "unique_key": "CI-311-BK-001",
        "created_date": datetime(2024, 6, 1, 8, 0, 0),
        "closed_date": datetime(2024, 6, 2, 10, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Catch Basin Clogged/Flooding (Use Comments) (SC)",
        "borough": "BROOKLYN",
        "incident_zip": "11215",
        "incident_address": "100 HOYT STREET",
        "street_name": "HOYT STREET",
        "cross_street_1": "5 STREET",
        "cross_street_2": "6 STREET",
        "status": "Closed",
        "resolution_description": "Catch basin cleaned.",
        "latitude": 40.6801,
        "longitude": -73.9870,
    },
    {
        "unique_key": "CI-311-BK-002",
        "created_date": datetime(2024, 6, 20, 9, 30, 0),
        "closed_date": datetime(2024, 6, 21, 11, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Catch Basin Clogged/Flooding (Use Comments) (SC)",
        "borough": "BROOKLYN",
        "incident_zip": "11215",
        "incident_address": "100 HOYT STREET",
        "street_name": "HOYT STREET",
        "cross_street_1": "5 STREET",
        "cross_street_2": "6 STREET",
        "status": "Closed",
        "resolution_description": "Catch basin cleaned again.",
        "latitude": 40.6801,
        "longitude": -73.9870,
    },
    {
        "unique_key": "CI-311-BK-003",
        "created_date": datetime(2024, 8, 15, 14, 0, 0),
        "closed_date": datetime(2024, 8, 16, 16, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Street Flooding (SJ)",
        "borough": "BROOKLYN",
        "incident_zip": "11215",
        "incident_address": "100 HOYT STREET",
        "street_name": "HOYT STREET",
        "cross_street_1": "5 STREET",
        "cross_street_2": "6 STREET",
        "status": "Closed",
        "resolution_description": "Street flooding complaint closed.",
        "latitude": 40.6801,
        "longitude": -73.9870,
    },
    {
        "unique_key": "CI-311-Q-001",
        "created_date": datetime(2024, 7, 1, 7, 0, 0),
        "closed_date": datetime(2024, 7, 1, 18, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Sewer Backup (Use Comments) (SA)",
        "borough": "QUEENS",
        "incident_zip": "11375",
        "incident_address": "80 DAVENPORT COURT",
        "street_name": "DAVENPORT COURT",
        "cross_street_1": "AUSTIN STREET",
        "cross_street_2": "YELLOWSTONE BLVD",
        "status": "Closed",
        "resolution_description": "Sewer backup investigated.",
        "latitude": 40.7210,
        "longitude": -73.8440,
    },
    {
        "unique_key": "CI-311-Q-002",
        "created_date": datetime(2024, 7, 25, 8, 15, 0),
        "closed_date": datetime(2024, 7, 26, 9, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Sewer Backup (Use Comments) (SA)",
        "borough": "QUEENS",
        "incident_zip": "11375",
        "incident_address": "80 DAVENPORT COURT",
        "street_name": "DAVENPORT COURT",
        "cross_street_1": "AUSTIN STREET",
        "cross_street_2": "YELLOWSTONE BLVD",
        "status": "Closed",
        "resolution_description": "Sewer backup returned after the prior close.",
        "latitude": 40.7210,
        "longitude": -73.8440,
    },
    {
        "unique_key": "CI-311-MN-001",
        "created_date": datetime(2024, 6, 10, 12, 0, 0),
        "closed_date": datetime(2024, 6, 11, 12, 0, 0),
        "agency": "DEP",
        "complaint_type": "Sewer",
        "descriptor": "Catch Basin Search (SC2)",
        "borough": "MANHATTAN",
        "incident_zip": "10001",
        "incident_address": "1 EXAMPLE AVENUE",
        "street_name": "EXAMPLE AVENUE",
        "cross_street_1": "WEST 30 STREET",
        "cross_street_2": "WEST 31 STREET",
        "status": "Closed",
        "resolution_description": "Single ticket; not a hotspot.",
        "latitude": 40.7480,
        "longitude": -73.9930,
    },
)

INSERT_SQL = """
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
    longitude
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
    %(longitude)s
)
ON CONFLICT (unique_key) DO UPDATE SET
    created_date = EXCLUDED.created_date,
    closed_date = EXCLUDED.closed_date,
    descriptor = EXCLUDED.descriptor,
    borough = EXCLUDED.borough,
    incident_address = EXCLUDED.incident_address,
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


def ensure_table() -> None:
    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()


def count_tickets() -> int:
    ensure_table()
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM raw.nyc311_drainage_requests")
            row = cur.fetchone()
            return int(row[0]) if row else 0


def seed_offline_fixtures() -> int:
    with _connect() as conn:
        conn.execute(CREATE_TABLE_SQL)
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, list(FIXTURE_TICKETS))
        conn.commit()
    return len(FIXTURE_TICKETS)


def try_nyc311_smoke() -> bool:
    token = os.getenv("SOCRATA_APP_TOKEN") or None
    config = ExtractConfig(
        database=load_database_config(),
        socrata_app_token=token,
        page_size=SMOKE_PAGE_SIZE,
        max_rows=SMOKE_MAX_ROWS,
        full_refresh=False,
        since=SMOKE_SINCE,
    )
    try:
        summary = run_extract(config)
    except Exception:
        LOGGER.exception("nyc311_smoke_failed")
        return False
    return int(summary.get("rows_upserted") or 0) > 0


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_table()
    live_ok = try_nyc311_smoke() and count_tickets() > 0
    # Always upsert the deterministic repeat-after-close fixtures so the
    # temporary-fix mart is non-empty even when the live smoke sample is thin.
    seeded = seed_offline_fixtures()
    source = "socrata+offline_fixture" if live_ok else "offline_fixture"
    print(f"loaded_nyc311 source={source} rows={count_tickets()} fixtures={seeded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
