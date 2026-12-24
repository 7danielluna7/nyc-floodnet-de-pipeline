"""Read-only FastMCP server exposing FloodNet warehouse and ML tools over stdio.

Run with::

    python -m mcp_server.server
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date
from typing import Any

from dotenv import load_dotenv

from ai.embeddings import get_embedder
from ai.hybrid_search import search_documents
from mcp_server.db import (
    connect_readonly,
    json_safe,
    query_borough_summary,
    query_drainage_hotspots,
    query_sensor_vulnerability,
    validate_borough,
    validate_doc_type,
    validate_mode,
    validate_non_negative_int,
    validate_query,
    validate_rain_mm,
    validate_tide_ft,
    validate_top_k,
    warehouse_summary,
)
from ml.train_flood_risk import (
    DEFAULT_RAIN_HOURS,
    FEATURE_QUERY,
    SENSOR_NAME_QUERY,
    apply_prediction_scenario,
    fit_calibrated_hist_gradient_boosting,
    latest_sensor_rows,
    rows_to_matrix,
)

LOGGER = logging.getLogger("mcp_server.server")

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

mcp = FastMCP(
    "nyc-floodnet",
    instructions=(
        "Read-only FloodNet warehouse tools. Search the hybrid RAG corpus, "
        "inspect sensor vulnerability and 311 drainage hotspots, compare "
        "borough flood vs 311 volume, and score a rain/tide flood-risk scenario."
    ),
)

_PREDICTION_CACHE: dict[str, Any] = {
    "fingerprint": None,
    "model": None,
    "rows": None,
    "sensors": None,
}


def reset_prediction_cache() -> None:
    """Clear the in-process calibrated model cache. Used by tests."""
    _PREDICTION_CACHE["fingerprint"] = None
    _PREDICTION_CACHE["model"] = None
    _PREDICTION_CACHE["rows"] = None
    _PREDICTION_CACHE["sensors"] = None


def search_flood_knowledge(
    query: str,
    mode: str = "hybrid",
    borough: str | None = None,
    doc_type: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Search FloodNet RAG documents with hybrid, vector, or lexical ranking."""
    query_text = validate_query(query)
    mode_name = validate_mode(mode)
    borough_name = validate_borough(borough)
    doc_type_name = validate_doc_type(doc_type)
    limit = validate_top_k(top_k)
    embedder = get_embedder()
    with connect_readonly() as conn:
        results = search_documents(
            conn,
            query_text,
            embedder,
            mode=mode_name,
            top_k=limit,
            borough=borough_name,
            doc_type=doc_type_name,
        )
    hits = [json_safe(asdict(result)) for result in results]
    return {
        "query": query_text,
        "mode": mode_name,
        "borough": borough_name,
        "doc_type": doc_type_name,
        "top_k": limit,
        "hit_count": len(hits),
        "hits": hits,
    }


def get_sensor_vulnerability(
    borough: str | None = None,
    min_flood_events: int = 0,
    top_k: int = 10,
) -> dict[str, Any]:
    """Return the most flood-prone sensors from marts.mart_sensor_vulnerability."""
    borough_name = validate_borough(borough)
    min_events = validate_non_negative_int(min_flood_events, "min_flood_events")
    limit = validate_top_k(top_k)
    with connect_readonly() as conn:
        rows = query_sensor_vulnerability(
            conn,
            borough=borough_name,
            min_flood_events=min_events,
            top_k=limit,
        )
    return {
        "borough": borough_name,
        "min_flood_events": min_events,
        "top_k": limit,
        "row_count": len(rows),
        "sensors": rows,
    }


def get_drainage_hotspots(
    borough: str | None = None,
    min_repeat_30d: int = 0,
    top_k: int = 10,
) -> dict[str, Any]:
    """Return chronic repeat-after-close NYC 311 DEP Sewer addresses."""
    borough_name = validate_borough(borough)
    min_repeats = validate_non_negative_int(min_repeat_30d, "min_repeat_30d")
    limit = validate_top_k(top_k)
    with connect_readonly() as conn:
        rows = query_drainage_hotspots(
            conn,
            borough=borough_name,
            min_repeat_30d=min_repeats,
            top_k=limit,
        )
    return {
        "borough": borough_name,
        "min_repeat_30d": min_repeats,
        "top_k": limit,
        "row_count": len(rows),
        "hotspots": rows,
    }


def get_borough_summary(borough: str | None = None) -> dict[str, Any]:
    """Compare FloodNet sensors/events with NYC 311 DEP Sewer tickets by borough."""
    borough_name = validate_borough(borough)
    with connect_readonly() as conn:
        rows = query_borough_summary(conn, borough=borough_name)
    return {
        "borough": borough_name,
        "row_count": len(rows),
        "boroughs": rows,
    }


def _feature_fingerprint(conn: Any) -> tuple[int, str | None]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS row_count, MAX(obs_date) AS max_obs_date
            FROM marts.mart_ml_flood_features
            """
        )
        row = cur.fetchone() or {}
    max_obs = row.get("max_obs_date")
    return int(row.get("row_count") or 0), None if max_obs is None else str(max_obs)


def _load_prediction_state(conn: Any) -> dict[str, Any]:
    fingerprint = _feature_fingerprint(conn)
    if (
        _PREDICTION_CACHE["fingerprint"] == fingerprint
        and _PREDICTION_CACHE["model"] is not None
        and _PREDICTION_CACHE["rows"] is not None
    ):
        return _PREDICTION_CACHE

    with conn.cursor() as cur:
        cur.execute(FEATURE_QUERY)
        rows = list(cur.fetchall())
        cur.execute(SENSOR_NAME_QUERY)
        sensor_rows = list(cur.fetchall())
    sensors = {str(row["sensor_id"]): dict(row) for row in sensor_rows}
    model = fit_calibrated_hist_gradient_boosting(rows) if rows else None
    _PREDICTION_CACHE["fingerprint"] = fingerprint
    _PREDICTION_CACHE["model"] = model
    _PREDICTION_CACHE["rows"] = rows
    _PREDICTION_CACHE["sensors"] = sensors
    LOGGER.info(
        "prediction_cache_refreshed rows=%s sensors=%s fingerprint=%s",
        len(rows),
        len(sensors),
        fingerprint,
    )
    return _PREDICTION_CACHE


def predict_storm_flood_risk(
    rain_mm: float,
    tide_ft: float,
    borough: str | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Score latest sensor state for a rain/tide scenario with the calibrated booster."""
    rain = validate_rain_mm(rain_mm)
    tide = validate_tide_ft(tide_ft)
    borough_name = validate_borough(borough)
    limit = validate_top_k(top_k)
    obs_date = date.today()
    with connect_readonly() as conn:
        state = _load_prediction_state(conn)
    rows = state["rows"] or []
    model = state["model"]
    sensors = state["sensors"] or {}
    if not rows or model is None:
        return {
            "rain_mm": rain,
            "tide_ft": tide,
            "borough": borough_name,
            "top_k": limit,
            "obs_date": obs_date.isoformat(),
            "row_count": 0,
            "predictions": [],
            "message": "marts.mart_ml_flood_features has no rows to score.",
        }

    latest_rows = latest_sensor_rows(rows)
    if borough_name is not None:
        latest_rows = [
            row for row in latest_rows if str(row.get("borough") or "") == borough_name
        ]
    scenario_rows = [
        apply_prediction_scenario(
            row,
            rain_mm=rain,
            tide_ft=tide,
            rain_hours=DEFAULT_RAIN_HOURS,
            obs_date=obs_date,
        )
        for row in latest_rows
    ]
    features, _labels = rows_to_matrix(scenario_rows)
    probabilities = model.predict_proba(features)[:, 1] if scenario_rows else []
    ranked: list[dict[str, Any]] = []
    for row, probability in zip(scenario_rows, probabilities, strict=True):
        sensor_id = str(row["sensor_id"])
        lookup = sensors.get(sensor_id, {})
        ranked.append(
            {
                "sensor_id": sensor_id,
                "sensor_name": lookup.get("sensor_name") or sensor_id,
                "borough": lookup.get("borough") or row.get("borough") or "Unknown",
                "calibrated_risk_pct": float(probability) * 100.0,
                "calibrated_flood_probability": float(probability),
                "days_sensor_active": int(row.get("days_sensor_active") or 0),
                "prior_flood_rate_per_year": float(row.get("prior_flood_rate_per_year") or 0.0),
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["calibrated_risk_pct"],
            -item["prior_flood_rate_per_year"],
            str(item["sensor_name"]),
        )
    )
    top = ranked[:limit]
    for index, item in enumerate(top, start=1):
        item["rank"] = index
    return {
        "rain_mm": rain,
        "tide_ft": tide,
        "borough": borough_name,
        "top_k": limit,
        "obs_date": obs_date.isoformat(),
        "rain_hours": DEFAULT_RAIN_HOURS,
        "row_count": len(top),
        "predictions": json_safe(top),
    }


def warehouse_summary_resource() -> str:
    """Return a compact JSON overview of warehouse tables, counts, and dates."""
    with connect_readonly() as conn:
        payload = warehouse_summary(conn)
    return json.dumps(payload, default=str)


def _register() -> None:
    mcp.tool()(search_flood_knowledge)
    mcp.tool()(get_sensor_vulnerability)
    mcp.tool()(get_drainage_hotspots)
    mcp.tool()(get_borough_summary)
    mcp.tool()(predict_storm_flood_risk)
    mcp.resource(
        "floodnet://warehouse/summary",
        name="warehouse_summary",
        description="Compact JSON overview of warehouse tables, row counts, and latest dates.",
        mime_type="application/json",
    )(warehouse_summary_resource)


_register()

TOOL_NAMES = (
    "search_flood_knowledge",
    "get_sensor_vulnerability",
    "get_drainage_hotspots",
    "get_borough_summary",
    "predict_storm_flood_risk",
)
RESOURCE_URI = "floodnet://warehouse/summary"


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
