"""Invoke the read-only MCP tools against the live CI warehouse."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_server.db import connect_readonly, session_is_read_only
from mcp_server.server import (
    get_borough_summary,
    get_drainage_hotspots,
    get_sensor_vulnerability,
    predict_storm_flood_risk,
    search_flood_knowledge,
    warehouse_summary_resource,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> int:
    load_dotenv()
    with connect_readonly() as conn:
        _require(session_is_read_only(conn), "MCP connection is not read-only")
        try:
            with conn.cursor() as cur:
                cur.execute("CREATE TEMP TABLE mcp_write_probe (id integer)")
        except Exception as exc:
            print(f"read_only_write_blocked error={type(exc).__name__}")
        else:
            raise SystemExit("read-only session allowed a write")

    search = search_flood_knowledge(
        "Which Queens sensors flood most during high tides?",
        mode="hybrid",
        top_k=5,
    )
    _require(search["hit_count"] >= 1, "search_flood_knowledge returned no hits")
    print("search_flood_knowledge", json.dumps(search["hits"][:2], default=str))

    sensors = get_sensor_vulnerability(top_k=5)
    _require(sensors["row_count"] >= 1, "get_sensor_vulnerability returned no rows")
    print("get_sensor_vulnerability", json.dumps(sensors["sensors"][:2], default=str))

    hotspots = get_drainage_hotspots(top_k=5)
    _require(hotspots["row_count"] >= 1, "get_drainage_hotspots returned no rows")
    print("get_drainage_hotspots", json.dumps(hotspots["hotspots"][:2], default=str))

    boroughs = get_borough_summary()
    _require(boroughs["row_count"] >= 1, "get_borough_summary returned no rows")
    print("get_borough_summary", json.dumps(boroughs["boroughs"], default=str))

    predictions = predict_storm_flood_risk(rain_mm=40.0, tide_ft=6.5, top_k=5)
    _require(predictions["row_count"] >= 1, "predict_storm_flood_risk returned no rows")
    print("predict_storm_flood_risk", json.dumps(predictions["predictions"][:2], default=str))

    summary = json.loads(warehouse_summary_resource())
    _require(summary.get("read_only") is True, "warehouse summary is not marked read-only")
    print("warehouse_summary", json.dumps(summary, default=str))
    print("mcp_smoke_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
