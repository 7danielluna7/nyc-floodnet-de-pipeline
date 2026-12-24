"""Offline tests for embeddings, corpus formatting, RRF, and hybrid search SQL."""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from ai.build_corpus import (
    borough_doc_id,
    build_documents,
    format_borough_document,
    format_hotspot_document,
    format_sensor_document,
    hotspot_doc_id,
    sensor_doc_id,
    slugify,
)
from ai.config import DEFAULT_EMBEDDING_DIMENSION, get_embedding_dimension
from ai.embeddings import (
    LocalHashEmbedder,
    OpenAICompatibleEmbedder,
    get_embedder,
    l2_normalize,
)
from ai.hybrid_search import (
    LEXICAL_SEARCH_SQL,
    VECTOR_SEARCH_SQL,
    SearchResult,
    build_filter_params,
    lexical_fallback_query,
    reciprocal_rank_fusion,
    search_documents,
    snippet_from_content,
)
from ai.schema import render_ai_rag_sql


def _l2_norm(values: list[float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def test_default_embedding_dimension_is_384(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_DIMENSION", raising=False)
    assert DEFAULT_EMBEDDING_DIMENSION == 384
    assert get_embedding_dimension({}) == 384
    assert get_embedding_dimension({"EMBEDDING_DIMENSION": "128"}) == 128


def test_local_hash_embeddings_are_deterministic_and_l2_normalized() -> None:
    embedder = LocalHashEmbedder(dimension=384)
    first = embedder.embed_texts(["Queens coastal flooding during high tides"])[0]
    second = embedder.embed_texts(["Queens coastal flooding during high tides"])[0]
    other = embedder.embed_texts(["Bronx catch basin repeat 311 hotspot"])[0]

    assert embedder.dimension == 384
    assert first == second
    assert first != other
    assert len(first) == 384
    assert _l2_norm(first) == pytest.approx(1.0, abs=1e-9)
    assert _l2_norm(other) == pytest.approx(1.0, abs=1e-9)


def test_local_hash_empty_text_still_returns_unit_vector() -> None:
    vector = LocalHashEmbedder(dimension=16).embed_texts([""])[0]
    assert len(vector) == 16
    assert _l2_norm(vector) == pytest.approx(1.0, abs=1e-9)


def test_l2_normalize_zero_vector() -> None:
    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_get_embedder_defaults_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    embedder = get_embedder(environ={})
    assert isinstance(embedder, LocalHashEmbedder)
    assert embedder.dimension == 384


def test_get_embedder_openai_requires_explicit_provider() -> None:
    embedder = get_embedder(
        "openai",
        environ={
            "EMBEDDING_API_KEY": "test-key",
            "EMBEDDING_BASE_URL": "http://127.0.0.1:11434/v1",
            "EMBEDDING_MODEL": "nomic-embed-text",
            "EMBEDDING_DIMENSION": "384",
        },
    )
    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert embedder.model == "nomic-embed-text"
    assert embedder.base_url == "http://127.0.0.1:11434/v1"


def test_openai_compatible_embedder_parses_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "data": [
            {"index": 1, "embedding": [0.0, 3.0, 4.0]},
            {"index": 0, "embedding": [3.0, 0.0, 4.0]},
        ]
    }

    class _Response:
        def read(self) -> bytes:
            return json.dumps(payload).encode("utf-8")

        def __enter__(self) -> "_Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float = 0) -> _Response:
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    embedder = OpenAICompatibleEmbedder(
        api_key="secret",
        base_url="https://example.test/v1",
        model="text-embedding-3-small",
        dimension=3,
    )
    vectors = embedder.embed_texts(["alpha", "beta"])
    assert captured["url"] == "https://example.test/v1/embeddings"
    assert captured["body"]["dimensions"] == 3
    assert vectors[0] == pytest.approx([0.6, 0.0, 0.8])
    assert vectors[1] == pytest.approx([0.0, 0.6, 0.8])


def test_rrf_math_prefers_documents_ranked_high_in_both_lists() -> None:
    fused = reciprocal_rank_fusion(
        {"a": 1, "b": 2, "c": 3},
        {"b": 1, "a": 3, "d": 2},
        k=60,
    )
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 62)
    assert [doc_id for doc_id, _score in fused][0] == "b"


def test_rrf_tie_breaking_uses_vector_rank_then_lexical_rank_then_doc_id() -> None:
    fused = reciprocal_rank_fusion(
        {"doc-b": 1, "doc-a": 2},
        {"doc-a": 1, "doc-b": 2},
        k=60,
    )
    # Both documents receive 1/61 + 1/62. Tie-break on better vector rank.
    assert fused[0][0] == "doc-b"
    assert fused[1][0] == "doc-a"
    assert fused[0][1] == pytest.approx(fused[1][1])

    same_vector = reciprocal_rank_fusion(
        {"zeta": 1, "alpha": 1},
        {},
        k=60,
    )
    # Identical vector ranks cannot actually occur, but equal scores then fall back to doc_id.
    equal_scores = reciprocal_rank_fusion({"b": 2, "a": 2}, {"a": 2, "b": 2}, k=10)
    assert [doc_id for doc_id, _ in equal_scores] == ["a", "b"]
    assert same_vector[0][1] == pytest.approx(same_vector[1][1])


def test_rrf_weights_can_favor_lexical_rank() -> None:
    fused = reciprocal_rank_fusion(
        {"vector-hit": 1, "lexical-hit": 5},
        {"lexical-hit": 1, "vector-hit": 5},
        k=60,
        vector_weight=0.1,
        lexical_weight=2.0,
    )
    assert fused[0][0] == "lexical-hit"


def test_sensor_hotspot_and_borough_doc_ids_are_deterministic() -> None:
    assert sensor_doc_id("Q-woodhull-ave-193rd-st-2msf80") == "sensor:Q-woodhull-ave-193rd-st-2msf80"
    assert borough_doc_id("Queens") == "borough:Queens"
    assert slugify("1043 ELDER AVENUE") == "1043-elder-avenue"
    assert (
        hotspot_doc_id("Bronx", "1043 ELDER AVENUE", "1043 elder avenue|bronx")
        == "hotspot:Bronx:1043-elder-avenue"
    )
    collided = hotspot_doc_id(
        "Bronx",
        "1043 ELDER AVENUE",
        "1043 elder avenue|bronx",
        used_ids={"hotspot:Bronx:1043-elder-avenue"},
    )
    assert collided.startswith("hotspot:Bronx:1043-elder-avenue:")
    assert collided == hotspot_doc_id(
        "Bronx",
        "1043 ELDER AVENUE",
        "1043 elder avenue|bronx",
        used_ids={"hotspot:Bronx:1043-elder-avenue"},
    )


def test_corpus_document_formatting_cites_exact_mart_numbers() -> None:
    sensor = format_sensor_document(
        {
            "sensor_id": "Q-woodhull-ave-193rd-st-2msf80",
            "sensor_name": "Q - Woodhull Ave/ 193rd St",
            "borough": "Queens",
            "event_count": 8,
            "avg_max_depth_inches": 4.125,
            "p90_max_depth_inches": 9.5,
            "avg_drain_time_mins": 85.3,
            "avg_drain_mins_per_inch": 12.4,
            "pct_events_over_12_in": 12.5,
            "p90_peak_rise_rate_in_per_hr": 3.2,
            "recurrence_percentile": 0.91,
            "drainage_percentile": 0.88,
            "severity_percentile": 0.90,
            "rise_rate_percentile": 0.87,
            "vulnerability_score": 88.50,
            "vulnerability_rank": 1,
        }
    )
    assert sensor.doc_id == "sensor:Q-woodhull-ave-193rd-st-2msf80"
    assert sensor.doc_type == "sensor_profile"
    assert sensor.source_table == "marts.mart_sensor_vulnerability"
    assert "8 flood events" in sensor.content
    assert "85.30 minutes" in sensor.content
    assert "88.50" in sensor.content
    assert "Queens" in sensor.content

    hotspot = format_hotspot_document(
        {
            "normalized_location_key": "1043 elder avenue|bronx",
            "sample_address": "1043 ELDER AVENUE",
            "borough": "Bronx",
            "incident_zip": "10472",
            "primary_category": "catch_basin",
            "total_tickets": 12,
            "repeat_within_30d": 10,
            "repeat_within_90d": 11,
            "repeat_within_180d": 11,
            "repeat_rate_180d": 0.909,
            "median_days_between_tickets": 4.0,
            "avg_hours_to_close": 18.2,
            "first_ticket_at": datetime(2024, 1, 2, 8, 0, 0),
            "last_ticket_at": datetime(2024, 2, 1, 9, 30, 0),
            "temporary_fix_score": 77.16,
            "temporary_fix_rank": 1,
        }
    )
    assert hotspot.doc_id == "hotspot:Bronx:1043-elder-avenue"
    assert "12 DEP Sewer tickets" in hotspot.content
    assert "2024-01-02" in hotspot.content
    assert "2024-02-01" in hotspot.content
    assert "90.9%" in hotspot.content
    assert "catch basin" in hotspot.content

    borough = format_borough_document(
        {
            "borough": "Queens",
            "floodnet_sensor_count": 80,
            "total_flood_events": 900,
            "avg_vulnerability_score": 42.1,
            "avg_drain_mins": 55.0,
            "total_311_drainage_tickets": 12000,
            "repeat_after_close_180d_count": 800,
            "temporary_fix_hotspot_count": 450,
        }
    )
    assert borough.doc_id == "borough:Queens"
    assert "80 FloodNet sensors" in borough.content
    assert "12,000 DEP drainage tickets" in borough.content
    assert "450" in borough.content


def test_build_documents_covers_all_three_doc_types() -> None:
    documents = build_documents(
        [
            {
                "sensor_id": "S1",
                "sensor_name": "Q - Beach 84 St",
                "borough": "Queens",
                "event_count": 3,
                "avg_max_depth_inches": 2.0,
                "p90_max_depth_inches": 3.0,
                "avg_drain_time_mins": 20.0,
                "avg_drain_mins_per_inch": 8.0,
                "pct_events_over_12_in": 0.0,
                "p90_peak_rise_rate_in_per_hr": 1.1,
                "recurrence_percentile": 0.4,
                "drainage_percentile": 0.5,
                "severity_percentile": 0.6,
                "rise_rate_percentile": 0.7,
                "vulnerability_score": 55.0,
                "vulnerability_rank": 10,
            }
        ],
        [
            {
                "normalized_location_key": "196 lee avenue|brooklyn",
                "sample_address": "196 LEE AVENUE",
                "borough": "Brooklyn",
                "incident_zip": "11211",
                "primary_category": "catch_basin",
                "total_tickets": 7,
                "repeat_within_30d": 6,
                "repeat_within_90d": 6,
                "repeat_within_180d": 6,
                "repeat_rate_180d": 1.0,
                "median_days_between_tickets": 3.0,
                "avg_hours_to_close": 12.0,
                "first_ticket_at": datetime(2024, 1, 1),
                "last_ticket_at": datetime(2024, 2, 1),
                "temporary_fix_score": 76.95,
                "temporary_fix_rank": 2,
            }
        ],
        [
            {
                "borough": "Brooklyn",
                "floodnet_sensor_count": 10,
                "total_flood_events": 40,
                "avg_vulnerability_score": 50.0,
                "avg_drain_mins": 30.0,
                "total_311_drainage_tickets": 100,
                "repeat_after_close_180d_count": 20,
                "temporary_fix_hotspot_count": 8,
            }
        ],
    )
    assert [document.doc_type for document in documents] == [
        "sensor_profile",
        "drainage_hotspot",
        "borough_summary",
    ]
    assert len({document.doc_id for document in documents}) == 3


def test_lexical_fallback_query_ors_unique_tokens() -> None:
    fallback = lexical_fallback_query(
        "Which Queens sensors flood most during high tides?"
    )
    assert fallback == "Which OR Queens OR sensors OR flood OR most OR during OR high OR tides"
    assert "OR" in fallback


def test_search_sql_is_fully_parameterized() -> None:
    for sql in (VECTOR_SEARCH_SQL, LEXICAL_SEARCH_SQL):
        assert "%(borough)s" in sql
        assert "%(doc_type)s" in sql
        assert "%(candidate_k)s" in sql
        assert "Queens" not in sql
        assert "sensor_profile" not in sql
        assert "{" not in sql
        assert "format(" not in sql.lower()
    assert "%(query_embedding)s" in VECTOR_SEARCH_SQL
    assert "<=>" in VECTOR_SEARCH_SQL
    assert "%(query)s" in LEXICAL_SEARCH_SQL
    assert "websearch_to_tsquery('english', %(query)s)" in LEXICAL_SEARCH_SQL
    params = build_filter_params(borough="Queens", doc_type="sensor_profile")
    assert params == {"borough": "Queens", "doc_type": "sensor_profile"}
    assert "Queens" not in VECTOR_SEARCH_SQL
    assert "Queens" not in LEXICAL_SEARCH_SQL


def test_schema_sql_keeps_384_default_and_can_render_other_dimensions() -> None:
    default_sql = render_ai_rag_sql()
    assert "vector(384)" in default_sql
    assert "USING hnsw (embedding vector_cosine_ops)" in default_sql
    assert "USING gin (content_tsv)" in default_sql
    custom_sql = render_ai_rag_sql(128)
    assert "vector(128)" in custom_sql
    assert "vector(384)" not in custom_sql


def test_snippet_truncates_long_content() -> None:
    snippet = snippet_from_content("word " * 200, limit=40)
    assert len(snippet) <= 40
    assert snippet.endswith("…")


class _FakeCursor:
    def __init__(self, rows_by_sql: dict[str, list[dict[str, Any]]]) -> None:
        self.rows_by_sql = rows_by_sql
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self._current: list[dict[str, Any]] = []

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        bound = params or {}
        self.executed.append((sql, bound))
        if "embedding <=>" in sql:
            self._current = list(self.rows_by_sql["vector"])
        elif "websearch_to_tsquery" in sql:
            self._current = list(self.rows_by_sql["lexical"])
        else:
            self._current = []

    def fetchall(self) -> list[dict[str, Any]]:
        return self._current

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeConn:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _FakeCursor:
        return self._cursor


def test_hybrid_search_end_to_end_with_mocked_postgres() -> None:
    vector_rows = [
        {
            "doc_id": "sensor:Q1",
            "doc_type": "sensor_profile",
            "title": "Queens coastal sensor",
            "borough": "Queens",
            "source_table": "marts.mart_sensor_vulnerability",
            "content": "Queens sensor floods during high tides near the coast.",
            "metadata": {"event_count": 9},
        },
        {
            "doc_id": "borough:Queens",
            "doc_type": "borough_summary",
            "title": "Queens borough summary",
            "borough": "Queens",
            "source_table": "marts.mart_borough_flood_vs_311",
            "content": "Queens borough flood and 311 comparison.",
            "metadata": {"total_flood_events": 900},
        },
    ]
    lexical_rows = [
        {
            "doc_id": "borough:Queens",
            "doc_type": "borough_summary",
            "title": "Queens borough summary",
            "borough": "Queens",
            "source_table": "marts.mart_borough_flood_vs_311",
            "content": "Queens borough flood and 311 comparison.",
            "metadata": {"total_flood_events": 900},
        },
        {
            "doc_id": "sensor:Q1",
            "doc_type": "sensor_profile",
            "title": "Queens coastal sensor",
            "borough": "Queens",
            "source_table": "marts.mart_sensor_vulnerability",
            "content": "Queens sensor floods during high tides near the coast.",
            "metadata": {"event_count": 9},
        },
    ]
    cursor = _FakeCursor({"vector": vector_rows, "lexical": lexical_rows})
    results = search_documents(
        _FakeConn(cursor),  # type: ignore[arg-type]
        "Which Queens sensors flood most during high tides?",
        LocalHashEmbedder(dimension=384),
        mode="hybrid",
        top_k=2,
        borough="Queens",
        doc_type=None,
    )
    assert len(results) == 2
    assert all(isinstance(result, SearchResult) for result in results)
    assert {result.doc_id for result in results} == {"sensor:Q1", "borough:Queens"}
    assert results[0].rrf_score >= results[1].rrf_score
    executed_sql = [sql for sql, _params in cursor.executed]
    assert any("embedding <=>" in sql for sql in executed_sql)
    assert any("websearch_to_tsquery" in sql for sql in executed_sql)
    for _sql, params in cursor.executed:
        assert params["borough"] == "Queens"
        assert params["doc_type"] is None
        assert "Queens" not in _sql


def test_search_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        search_documents(MagicMock(), "  ", LocalHashEmbedder())
