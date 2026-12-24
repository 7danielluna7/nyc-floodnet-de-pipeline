"""Read-only warehouse access, input validation, and parameterized SQL.

Every MCP connection is opened with ``default_transaction_read_only=on`` and a
10-second statement timeout. Tool SQL uses ``%s`` placeholders exclusively.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Mapping, Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from ai.config import DOC_TYPES

NYC_BOROUGHS = (
    "Brooklyn",
    "Queens",
    "Manhattan",
    "Bronx",
    "Staten Island",
)
SEARCH_MODES = ("hybrid", "vector", "lexical")
MIN_TOP_K = 1
MAX_TOP_K = 25
MAX_QUERY_CHARS = 500
MIN_RAIN_MM = 0.0
MAX_RAIN_MM = 500.0
MIN_TIDE_FT = 0.0
MAX_TIDE_FT = 20.0
READ_ONLY_OPTIONS = "-c default_transaction_read_only=on -c statement_timeout=10000"

SENSOR_VULNERABILITY_SQL = """
SELECT
    sensor_id,
    sensor_name,
    borough,
    event_count,
    avg_max_depth_inches,
    p90_max_depth_inches,
    avg_drain_time_mins,
    avg_drain_mins_per_inch,
    pct_events_over_12_in,
    p90_peak_rise_rate_in_per_hr,
    recurrence_percentile,
    drainage_percentile,
    severity_percentile,
    rise_rate_percentile,
    vulnerability_score,
    vulnerability_rank
FROM marts.mart_sensor_vulnerability
WHERE (%s::text IS NULL OR borough = %s)
  AND event_count >= %s
ORDER BY event_count DESC, vulnerability_score DESC, sensor_id
LIMIT %s
"""

DRAINAGE_HOTSPOTS_SQL = """
SELECT
    normalized_location_key,
    sample_address,
    borough,
    incident_zip,
    primary_category,
    total_tickets,
    repeat_within_30d,
    repeat_within_90d,
    repeat_within_180d,
    repeat_rate_180d,
    median_days_between_tickets,
    avg_hours_to_close,
    first_ticket_at,
    last_ticket_at,
    temporary_fix_score,
    temporary_fix_rank
FROM marts.mart_temporary_fix_hotspots
WHERE (%s::text IS NULL OR borough = %s)
  AND repeat_within_30d >= %s
ORDER BY temporary_fix_score DESC, total_tickets DESC, normalized_location_key
LIMIT %s
"""

BOROUGH_SUMMARY_SQL = """
SELECT
    borough,
    floodnet_sensor_count,
    total_flood_events,
    avg_vulnerability_score,
    avg_drain_mins,
    total_311_drainage_tickets,
    repeat_after_close_180d_count,
    temporary_fix_hotspot_count
FROM marts.mart_borough_flood_vs_311
WHERE (%s::text IS NULL OR borough = %s)
ORDER BY borough
"""

WAREHOUSE_TABLES: tuple[tuple[str, str, str | None], ...] = (
    ("raw.flood_events", "raw.flood_events", "flood_start_time"),
    ("raw.flood_readings", "raw.flood_readings", None),
    ("raw.nyc311_drainage_requests", "raw.nyc311_drainage_requests", "created_date"),
    ("raw.nyc_daily_weather", "raw.nyc_daily_weather", "obs_date"),
    ("raw.nyc_daily_tides", "raw.nyc_daily_tides", "obs_date"),
    ("marts.dim_sensor", "marts.dim_sensor", "last_flood_at"),
    ("marts.fct_flood_events", "marts.fct_flood_events", "flood_start_time"),
    ("marts.mart_sensor_vulnerability", "marts.mart_sensor_vulnerability", None),
    ("marts.mart_temporary_fix_hotspots", "marts.mart_temporary_fix_hotspots", "last_ticket_at"),
    ("marts.mart_borough_flood_vs_311", "marts.mart_borough_flood_vs_311", None),
    ("marts.mart_ml_flood_features", "marts.mart_ml_flood_features", "obs_date"),
    ("ai.knowledge_documents", "ai.knowledge_documents", "updated_at"),
)

READINGS_LATEST_SQL = """
SELECT MAX(events.flood_start_time) AS latest
FROM raw.flood_readings AS readings
INNER JOIN raw.flood_events AS events
    ON readings.event_id = events.event_id
"""


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    user: str
    password: str
    dbname: str


def _first_env(env: Mapping[str, str], *keys: str, default: str) -> str:
    for key in keys:
        value = env.get(key)
        if value is not None and str(value).strip() != "":
            return str(value)
    return default


def load_database_config(environ: Mapping[str, str] | None = None) -> DatabaseConfig:
    """Load warehouse settings from POSTGRES_* or libpq PG* variables."""
    env = environ if environ is not None else os.environ
    return DatabaseConfig(
        host=_first_env(env, "POSTGRES_HOST", "PGHOST", default="127.0.0.1"),
        port=int(_first_env(env, "POSTGRES_PORT", "PGPORT", default="5432")),
        user=_first_env(env, "POSTGRES_USER", "PGUSER", default="floodnet"),
        password=_first_env(
            env,
            "POSTGRES_PASSWORD",
            "PGPASSWORD",
            default="floodnet_dev_password",
        ),
        dbname=_first_env(env, "POSTGRES_DB", "PGDATABASE", default="floodnet"),
    )


def json_safe(value: Any) -> Any:
    """Convert warehouse values into JSON-serializable Python types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (ValueError, AttributeError):
            pass
    return str(value)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def validate_top_k(top_k: Any) -> int:
    parsed = _require_int(top_k, "top_k")
    if parsed < MIN_TOP_K or parsed > MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}")
    return parsed


def validate_borough(borough: Any) -> str | None:
    if borough is None:
        return None
    if not isinstance(borough, str) or not borough.strip():
        allowed = ", ".join(NYC_BOROUGHS)
        raise ValueError(f"borough must be one of {allowed}")
    lookup = {name.lower(): name for name in NYC_BOROUGHS}
    canonical = lookup.get(borough.strip().lower())
    if canonical is None:
        allowed = ", ".join(NYC_BOROUGHS)
        raise ValueError(f"borough must be one of {allowed}")
    return canonical


def validate_mode(mode: Any) -> str:
    if not isinstance(mode, str) or mode.strip().lower() not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {SEARCH_MODES}")
    return mode.strip().lower()


def validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    text = query.strip()
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
    return text


def validate_doc_type(doc_type: Any) -> str | None:
    if doc_type is None:
        return None
    if not isinstance(doc_type, str) or doc_type not in DOC_TYPES:
        raise ValueError(f"doc_type must be one of {DOC_TYPES}")
    return doc_type


def validate_non_negative_int(value: Any, name: str) -> int:
    parsed = _require_int(value, name)
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0")
    return parsed


def validate_rain_mm(rain_mm: Any) -> float:
    parsed = _require_number(rain_mm, "rain_mm")
    if parsed < MIN_RAIN_MM or parsed > MAX_RAIN_MM:
        raise ValueError(f"rain_mm must be between {MIN_RAIN_MM} and {MAX_RAIN_MM}")
    return parsed


def validate_tide_ft(tide_ft: Any) -> float:
    parsed = _require_number(tide_ft, "tide_ft")
    if parsed < MIN_TIDE_FT or parsed > MAX_TIDE_FT:
        raise ValueError(f"tide_ft must be between {MIN_TIDE_FT} and {MAX_TIDE_FT}")
    return parsed


def connect_readonly(
    environ: Mapping[str, str] | None = None,
) -> psycopg.Connection[Any]:
    """Open a read-only Postgres session with a 10s statement timeout."""
    load_dotenv()
    config = load_database_config(environ)
    conn = psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
        options=READ_ONLY_OPTIONS,
        row_factory=dict_row,
        autocommit=True,
    )
    with conn.cursor() as cur:
        cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        cur.execute("SET statement_timeout = '10s'")
    return conn


def fetch_all(
    conn: psycopg.Connection[Any],
    sql: str,
    params: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [json_safe(dict(row)) for row in rows]


def fetch_one(
    conn: psycopg.Connection[Any],
    sql: str,
    params: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
    if row is None:
        return None
    return json_safe(dict(row))


def query_sensor_vulnerability(
    conn: psycopg.Connection[Any],
    *,
    borough: str | None,
    min_flood_events: int,
    top_k: int,
) -> list[dict[str, Any]]:
    return fetch_all(
        conn,
        SENSOR_VULNERABILITY_SQL,
        (borough, borough, min_flood_events, top_k),
    )


def query_drainage_hotspots(
    conn: psycopg.Connection[Any],
    *,
    borough: str | None,
    min_repeat_30d: int,
    top_k: int,
) -> list[dict[str, Any]]:
    return fetch_all(
        conn,
        DRAINAGE_HOTSPOTS_SQL,
        (borough, borough, min_repeat_30d, top_k),
    )


def query_borough_summary(
    conn: psycopg.Connection[Any],
    *,
    borough: str | None,
) -> list[dict[str, Any]]:
    return fetch_all(conn, BOROUGH_SUMMARY_SQL, (borough, borough))


def _table_exists(conn: psycopg.Connection[Any], qualified_name: str) -> bool:
    schema, table = qualified_name.split(".", 1)
    row = fetch_one(
        conn,
        """
        SELECT 1 AS present
        FROM information_schema.tables
        WHERE table_schema = %s AND table_name = %s
        """,
        (schema, table),
    )
    return row is not None


def warehouse_summary(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """Return row counts and latest dates for warehouse tables."""
    tables: list[dict[str, Any]] = []
    for label, qualified_name, date_column in WAREHOUSE_TABLES:
        entry: dict[str, Any] = {
            "table": label,
            "available": False,
            "row_count": 0,
            "latest": None,
        }
        if not _table_exists(conn, qualified_name):
            tables.append(entry)
            continue
        count_row = fetch_one(conn, f"SELECT COUNT(*) AS row_count FROM {qualified_name}")
        entry["available"] = True
        entry["row_count"] = int((count_row or {}).get("row_count") or 0)
        if qualified_name == "raw.flood_readings":
            latest_row = fetch_one(conn, READINGS_LATEST_SQL)
            entry["latest"] = None if latest_row is None else latest_row.get("latest")
        elif date_column is not None:
            latest_row = fetch_one(
                conn,
                f"SELECT MAX({date_column}) AS latest FROM {qualified_name}",
            )
            entry["latest"] = None if latest_row is None else latest_row.get("latest")
        tables.append(entry)
    return {
        "warehouse": "nyc-floodnet",
        "read_only": True,
        "tables": tables,
    }


def session_is_read_only(conn: psycopg.Connection[Any]) -> bool:
    row = fetch_one(conn, "SHOW default_transaction_read_only")
    if row is None:
        return False
    value = next(iter(row.values()))
    return str(value).lower() in {"on", "true", "1"}
