"""Offline tests for the read-only FloodNet MCP server."""

from __future__ import annotations

import asyncio
import inspect
import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pytest

from ai.hybrid_search import SearchResult
from mcp_server.db import (
    BOROUGH_SUMMARY_SQL,
    DRAINAGE_HOTSPOTS_SQL,
    READ_ONLY_OPTIONS,
    SENSOR_VULNERABILITY_SQL,
    connect_readonly,
    json_safe,
    load_database_config,
    query_borough_summary,
    query_drainage_hotspots,
    query_sensor_vulnerability,
    session_is_read_only,
    validate_borough,
    validate_mode,
    validate_query,
    validate_rain_mm,
    validate_tide_ft,
    validate_top_k,
    warehouse_summary,
)
from mcp_server.server import (
    RESOURCE_URI,
    TOOL_NAMES,
    get_borough_summary,
    get_drainage_hotspots,
    get_sensor_vulnerability,
    mcp,
    predict_storm_flood_risk,
    reset_prediction_cache,
    search_flood_knowledge,
    warehouse_summary_resource,
)


def _run(value: Any) -> Any:
    if inspect.isawaitable(value):
        return asyncio.run(value)
    return value


def _tool_schema(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    assert isinstance(schema, dict)
    return schema


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = list(rows or [])
        self.executed: list[tuple[str, Any]] = []
        self._current: list[dict[str, Any]] = []

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        self._current = list(self.rows)

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._current)

    def fetchone(self) -> dict[str, Any] | None:
        if not self._current:
            return None
        return self._current[0]

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeConn:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_mcp_registers_five_tools_and_warehouse_resource() -> None:
    tools = _run(mcp.list_tools())
    names = {tool.name for tool in tools}
    assert set(TOOL_NAMES) <= names
    assert "execute_sql" not in names
    assert "run_sql" not in names
    resources = _run(mcp.list_resources())
    uris = {str(resource.uri) for resource in resources}
    assert RESOURCE_URI in uris

    by_name = {tool.name: tool for tool in tools}
    search_schema = _tool_schema(by_name["search_flood_knowledge"])
    assert set(search_schema["required"]) == {"query"}
    assert "mode" in search_schema["properties"]
    assert "borough" in search_schema["properties"]
    assert "doc_type" in search_schema["properties"]
    assert "top_k" in search_schema["properties"]

    predict_schema = _tool_schema(by_name["predict_storm_flood_risk"])
    assert set(predict_schema["required"]) == {"rain_mm", "tide_ft"}
    borough_schema = _tool_schema(by_name["get_borough_summary"])
    assert "borough" in borough_schema["properties"]


def test_validate_top_k_bounds() -> None:
    assert validate_top_k(1) == 1
    assert validate_top_k(25) == 25
    with pytest.raises(ValueError, match="top_k must be an integer between 1 and 25"):
        validate_top_k(0)
    with pytest.raises(ValueError, match="top_k must be an integer between 1 and 25"):
        validate_top_k(26)
    with pytest.raises(ValueError, match="top_k must be an integer"):
        validate_top_k(True)


def test_validate_borough_is_case_insensitive() -> None:
    assert validate_borough(None) is None
    assert validate_borough("queens") == "Queens"
    assert validate_borough("STATEN ISLAND") == "Staten Island"
    with pytest.raises(ValueError, match="borough must be one of"):
        validate_borough("Narnia")
    with pytest.raises(ValueError, match="borough must be one of"):
        validate_borough("Unknown")


def test_validate_mode_query_rain_and_tide() -> None:
    assert validate_mode("HYBRID") == "hybrid"
    with pytest.raises(ValueError, match="mode must be one of"):
        validate_mode("semantic")
    with pytest.raises(ValueError, match="non-empty"):
        validate_query("   ")
    with pytest.raises(ValueError, match="at most 500"):
        validate_query("x" * 501)
    assert validate_rain_mm(0) == 0.0
    assert validate_rain_mm(500) == 500.0
    with pytest.raises(ValueError, match="rain_mm must be between"):
        validate_rain_mm(-0.1)
    with pytest.raises(ValueError, match="rain_mm must be between"):
        validate_rain_mm(500.1)
    with pytest.raises(ValueError, match="tide_ft must be between"):
        validate_tide_ft(-1)
    with pytest.raises(ValueError, match="tide_ft must be between"):
        validate_tide_ft(20.1)


def test_tool_functions_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="top_k"):
        search_flood_knowledge("Queens tides", top_k=0)
    with pytest.raises(ValueError, match="borough"):
        get_sensor_vulnerability(borough="Atlantis")
    with pytest.raises(ValueError, match="rain_mm"):
        predict_storm_flood_risk(rain_mm=-5.0, tide_ft=6.5)
    with pytest.raises(ValueError, match="mode"):
        search_flood_knowledge("Queens tides", mode="semantic")
    with pytest.raises(ValueError, match="non-empty"):
        search_flood_knowledge("")


def test_sql_is_parameterized_and_has_no_arbitrary_execution() -> None:
    for sql in (SENSOR_VULNERABILITY_SQL, DRAINAGE_HOTSPOTS_SQL, BOROUGH_SUMMARY_SQL):
        assert "%s" in sql
        assert "Queens" not in sql
        assert "{" not in sql
        assert "format(" not in sql.lower()
        assert ";" not in sql.strip().rstrip(";")
    assert "marts.mart_sensor_vulnerability" in SENSOR_VULNERABILITY_SQL
    assert "event_count" in SENSOR_VULNERABILITY_SQL
    assert "vulnerability_score" in SENSOR_VULNERABILITY_SQL
    assert "marts.mart_temporary_fix_hotspots" in DRAINAGE_HOTSPOTS_SQL
    assert "repeat_within_30d" in DRAINAGE_HOTSPOTS_SQL
    assert "marts.mart_borough_flood_vs_311" in BOROUGH_SUMMARY_SQL
    assert "total_311_drainage_tickets" in BOROUGH_SUMMARY_SQL


def test_connect_readonly_sets_session_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    fake_cursor = _FakeCursor()
    fake_conn = _FakeConn(fake_cursor)

    def fake_connect(**kwargs: Any) -> _FakeConn:
        captured.update(kwargs)
        return fake_conn

    monkeypatch.setattr("mcp_server.db.psycopg.connect", fake_connect)
    monkeypatch.setattr("mcp_server.db.load_dotenv", lambda: None)
    conn = connect_readonly(
        {
            "PGHOST": "127.0.0.1",
            "PGPORT": "5432",
            "PGDATABASE": "floodnet",
            "PGUSER": "floodnet",
            "PGPASSWORD": "secret",
        }
    )
    assert conn is fake_conn
    assert captured["options"] == READ_ONLY_OPTIONS
    assert "default_transaction_read_only=on" in captured["options"]
    assert "statement_timeout=10000" in captured["options"]
    executed = [sql for sql, _params in fake_cursor.executed]
    assert any("TRANSACTION READ ONLY" in sql for sql in executed)
    assert any("statement_timeout" in sql for sql in executed)
    assert captured["dbname"] == "floodnet"
    assert captured["password"] == "secret"


def test_load_database_config_prefers_postgres_then_pg_aliases() -> None:
    config = load_database_config(
        {
            "POSTGRES_HOST": "db.internal",
            "PGHOST": "ignored",
            "PGPORT": "6543",
            "PGDATABASE": "floodnet",
            "PGUSER": "reader",
            "PGPASSWORD": "pw",
        }
    )
    assert config.host == "db.internal"
    assert config.port == 6543
    assert config.user == "reader"
    assert config.dbname == "floodnet"


def test_json_safe_converts_warehouse_types() -> None:
    payload = json_safe(
        {
            "score": Decimal("88.50"),
            "obs_date": date(2026, 1, 2),
            "seen_at": datetime(2026, 1, 2, 3, 4, 5),
        }
    )
    assert payload == {
        "score": 88.5,
        "obs_date": "2026-01-02",
        "seen_at": "2026-01-02T03:04:05",
    }


def test_query_helpers_bind_borough_and_limits() -> None:
    cursor = _FakeCursor(
        [
            {
                "sensor_id": "Q1",
                "borough": "Queens",
                "event_count": 8,
                "vulnerability_score": Decimal("88.50"),
            }
        ]
    )
    rows = query_sensor_vulnerability(
        _FakeConn(cursor),  # type: ignore[arg-type]
        borough="Queens",
        min_flood_events=2,
        top_k=5,
    )
    assert rows[0]["vulnerability_score"] == 88.5
    sql, params = cursor.executed[0]
    assert sql == SENSOR_VULNERABILITY_SQL
    assert params == ("Queens", "Queens", 2, 5)

    cursor = _FakeCursor([{"sample_address": "1043 ELDER AVENUE", "repeat_within_30d": 10}])
    query_drainage_hotspots(
        _FakeConn(cursor),  # type: ignore[arg-type]
        borough="Bronx",
        min_repeat_30d=3,
        top_k=4,
    )
    assert cursor.executed[0][1] == ("Bronx", "Bronx", 3, 4)

    cursor = _FakeCursor([{"borough": "Queens", "total_flood_events": 12}])
    query_borough_summary(_FakeConn(cursor), borough=None)  # type: ignore[arg-type]
    assert cursor.executed[0][1] == (None, None)


def test_search_flood_knowledge_returns_citation_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    result = SearchResult(
        doc_id="sensor:Q1",
        doc_type="sensor_profile",
        title="Queens coastal sensor",
        borough="Queens",
        source_table="marts.mart_sensor_vulnerability",
        rrf_score=0.032,
        vector_rank=1,
        lexical_rank=2,
        snippet="Queens sensor floods during high tides.",
        metadata={"event_count": 9},
    )
    monkeypatch.setattr(
        "mcp_server.server.search_documents",
        lambda *args, **kwargs: [result],
    )
    monkeypatch.setattr("mcp_server.server.get_embedder", lambda: object())
    monkeypatch.setattr(
        "mcp_server.server.connect_readonly",
        lambda: _FakeConn(_FakeCursor()),
    )
    payload = search_flood_knowledge(
        "Which Queens sensors flood most during high tides?",
        mode="hybrid",
        borough="queens",
        top_k=5,
    )
    hit = payload["hits"][0]
    assert payload["borough"] == "Queens"
    for key in (
        "doc_id",
        "doc_type",
        "title",
        "borough",
        "source_table",
        "rrf_score",
        "vector_rank",
        "lexical_rank",
        "snippet",
        "metadata",
    ):
        assert key in hit
    json.dumps(payload)


def test_mart_tools_return_structured_json(monkeypatch: pytest.MonkeyPatch) -> None:
    sensor_rows = [
        {
            "sensor_id": "Q1",
            "sensor_name": "Q - Woodhull Ave/ 193rd St",
            "borough": "Queens",
            "event_count": 8,
            "vulnerability_score": 88.5,
            "vulnerability_rank": 1,
        }
    ]
    hotspot_rows = [
        {
            "sample_address": "1043 ELDER AVENUE",
            "borough": "Bronx",
            "repeat_within_30d": 10,
            "temporary_fix_score": 77.16,
        }
    ]
    borough_rows = [
        {
            "borough": "Queens",
            "floodnet_sensor_count": 80,
            "total_flood_events": 900,
            "total_311_drainage_tickets": 12000,
        }
    ]
    monkeypatch.setattr(
        "mcp_server.server.connect_readonly",
        lambda: _FakeConn(_FakeCursor()),
    )
    monkeypatch.setattr(
        "mcp_server.server.query_sensor_vulnerability",
        lambda *args, **kwargs: sensor_rows,
    )
    monkeypatch.setattr(
        "mcp_server.server.query_drainage_hotspots",
        lambda *args, **kwargs: hotspot_rows,
    )
    monkeypatch.setattr(
        "mcp_server.server.query_borough_summary",
        lambda *args, **kwargs: borough_rows,
    )

    sensors = get_sensor_vulnerability(borough="Queens", min_flood_events=1, top_k=5)
    assert sensors["sensors"][0]["event_count"] == 8
    json.dumps(sensors)

    hotspots = get_drainage_hotspots(borough="Bronx", min_repeat_30d=1, top_k=5)
    assert hotspots["hotspots"][0]["sample_address"] == "1043 ELDER AVENUE"
    json.dumps(hotspots)

    summary = get_borough_summary(borough="Queens")
    assert summary["boroughs"][0]["total_311_drainage_tickets"] == 12000
    json.dumps(summary)


def test_predict_storm_flood_risk_uses_cached_model(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_prediction_cache()
    feature_row = {
        "sensor_id": "Q1",
        "obs_date": date(2026, 6, 1),
        "borough": "Queens",
        "latitude": 40.7,
        "longitude": -73.8,
        "sensor_first_active_date": date(2024, 1, 1),
        "days_sensor_active": 800,
        "month": 6,
        "day_of_year": 153,
        "is_hurricane_season": 1,
        "temporary_fix_hotspot_count": 4,
        "repeat_after_close_180d_count": 10,
        "precipitation_sum_mm": 2.0,
        "rain_sum_mm": 2.0,
        "precipitation_hours": 1.0,
        "wind_speed_10m_max": 12.0,
        "rain_3d_sum": 4.0,
        "rain_7d_sum": 8.0,
        "max_tide_ft": 4.0,
        "tide_range_ft": 3.0,
        "prior_flood_count": 3,
        "prior_flood_count_30d": 1,
        "prior_flood_count_90d": 2,
        "prior_flood_rate_per_year": 1.4,
        "prior_flood_rate_30d": 0.03,
        "prior_flood_rate_90d": 0.02,
        "prior_avg_max_depth_inches": 5.0,
        "prior_avg_drain_mins": 40.0,
        "days_since_last_flood": 12,
        "nearby_311_tickets_500m_7d": 1,
        "nearby_311_tickets_500m_30d": 2,
        "nearby_311_tickets_500m_90d": 3,
        "nearby_311_catch_basin_500m_30d": 1,
        "did_flood": 1,
    }
    dry_row = dict(feature_row)
    dry_row["obs_date"] = date(2026, 5, 1)
    dry_row["did_flood"] = 0
    dry_row["precipitation_sum_mm"] = 0.0

    class _PredictCursor(_FakeCursor):
        def execute(self, sql: str, params: Any = None) -> None:
            self.executed.append((sql, params))
            if "COUNT(*)" in sql and "mart_ml_flood_features" in sql:
                self._current = [{"row_count": 2, "max_obs_date": date(2026, 6, 1)}]
            elif "FROM marts.mart_ml_flood_features" in sql:
                self._current = [dry_row, feature_row]
            elif "FROM marts.dim_sensor" in sql:
                self._current = [
                    {
                        "sensor_id": "Q1",
                        "sensor_name": "Q - Woodhull Ave/ 193rd St",
                        "borough": "Queens",
                    }
                ]
            else:
                self._current = []

    fake_conn = _FakeConn(_PredictCursor())
    monkeypatch.setattr("mcp_server.server.connect_readonly", lambda: fake_conn)

    fit_calls = {"count": 0}
    real_fit = __import__(
        "ml.train_flood_risk", fromlist=["fit_calibrated_hist_gradient_boosting"]
    ).fit_calibrated_hist_gradient_boosting

    def counting_fit(rows: Any, numeric_features: Any = None) -> Any:
        fit_calls["count"] += 1
        if numeric_features is None:
            return real_fit(rows)
        return real_fit(rows, numeric_features)

    monkeypatch.setattr(
        "mcp_server.server.fit_calibrated_hist_gradient_boosting",
        counting_fit,
    )

    first = predict_storm_flood_risk(rain_mm=40.0, tide_ft=6.5, borough="Queens", top_k=5)
    second = predict_storm_flood_risk(rain_mm=40.0, tide_ft=6.5, borough="Queens", top_k=5)
    assert fit_calls["count"] == 1
    assert first["predictions"][0]["sensor_id"] == "Q1"
    assert "calibrated_flood_probability" in first["predictions"][0]
    assert "days_sensor_active" in first["predictions"][0]
    assert "prior_flood_rate_per_year" in first["predictions"][0]
    assert first["predictions"] == second["predictions"]
    json.dumps(first)
    reset_prediction_cache()


def test_warehouse_summary_resource_is_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mcp_server.server.connect_readonly",
        lambda: _FakeConn(_FakeCursor()),
    )
    monkeypatch.setattr(
        "mcp_server.server.warehouse_summary",
        lambda conn: {
            "warehouse": "nyc-floodnet",
            "read_only": True,
            "tables": [{"table": "marts.dim_sensor", "row_count": 3, "latest": None}],
        },
    )
    payload = json.loads(warehouse_summary_resource())
    assert payload["read_only"] is True
    assert payload["tables"][0]["table"] == "marts.dim_sensor"


def test_session_is_read_only_reads_show_output() -> None:
    cursor = _FakeCursor([{"default_transaction_read_only": "on"}])
    assert session_is_read_only(_FakeConn(cursor)) is True  # type: ignore[arg-type]


def test_warehouse_summary_skips_missing_tables() -> None:
    class _SummaryCursor(_FakeCursor):
        def execute(self, sql: str, params: Any = None) -> None:
            self.executed.append((sql, params))
            if "information_schema.tables" in sql:
                schema, table = params
                present = schema == "marts" and table == "dim_sensor"
                self._current = [{"present": 1}] if present else []
            elif "COUNT(*)" in sql:
                self._current = [{"row_count": 4}]
            elif "MAX(" in sql:
                self._current = [{"latest": date(2026, 2, 1)}]
            else:
                self._current = []

        def fetchone(self) -> dict[str, Any] | None:
            if not self._current:
                return None
            return self._current[0]

    payload = warehouse_summary(_FakeConn(_SummaryCursor()))  # type: ignore[arg-type]
    dim = next(item for item in payload["tables"] if item["table"] == "marts.dim_sensor")
    missing = next(item for item in payload["tables"] if item["table"] == "raw.flood_events")
    assert dim["available"] is True
    assert dim["row_count"] == 4
    assert missing["available"] is False
