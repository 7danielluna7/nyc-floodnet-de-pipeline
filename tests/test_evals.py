"""Offline tests for IR metrics, eval gates, groundedness, and report serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from psycopg.errors import ReadOnlySqlTransaction

from evals.metrics import (
    capped_recall_at_k,
    hit_at_k,
    latency_percentiles,
    mrr_at_k,
    recall_at_k,
)
from evals.run_evals import (
    CorpusDocument,
    build_report,
    cases_for_profile,
    check_prediction_bounds,
    check_readonly_write,
    check_search_citations,
    document_matches_relevance,
    evaluate_quality_gates,
    format_scorecard,
    load_golden_queries,
    mean_predicted_risk,
    relevant_doc_ids,
    score_retrieval_run,
    serialize_report,
    storm_risk_is_monotonic,
)


GOLDEN_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_queries.json"


def _doc(
    doc_id: str,
    *,
    doc_type: str = "sensor_profile",
    borough: str | None = "Queens",
    title: str = "Queens FloodNet sensor",
    content: str = "Queens flood events",
    source_table: str = "marts.mart_sensor_vulnerability",
    metadata: dict[str, Any] | None = None,
) -> CorpusDocument:
    return CorpusDocument(
        doc_id=doc_id,
        doc_type=doc_type,
        title=title,
        content=content,
        borough=borough,
        source_table=source_table,
        metadata=metadata or {},
    )


def test_recall_at_k_counts_gold_coverage() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = ["b", "d", "e"]
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert recall_at_k(["b", "d", "e"], relevant, 3) == 1.0


def test_capped_recall_at_k_uses_min_gold_and_k() -> None:
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["b", "d", "x", "y", "z", "w"]
    assert capped_recall_at_k(retrieved, relevant, 5) == pytest.approx(2 / 5)
    assert capped_recall_at_k(["b", "d", "x", "y", "z"], relevant, 5) == 1.0
    assert capped_recall_at_k(["gold"], ["gold"], 5) == 1.0
    assert capped_recall_at_k(["miss"], ["gold"], 5) == 0.0


def test_hit_at_k_is_binary() -> None:
    retrieved = ["x", "y", "gold"]
    assert hit_at_k(retrieved, ["gold"], 2) == 0.0
    assert hit_at_k(retrieved, ["gold"], 3) == 1.0
    assert hit_at_k(retrieved, ["missing"], 3) == 0.0
    assert hit_at_k(["gold"], ["gold"], 1) == 1.0


def test_mrr_at_k_uses_first_relevant_rank() -> None:
    retrieved = ["miss", "gold", "other"]
    assert mrr_at_k(retrieved, ["gold"], 3) == pytest.approx(0.5)
    assert mrr_at_k(["gold", "miss"], ["gold"], 3) == 1.0
    assert mrr_at_k(retrieved, ["gold"], 1) == 0.0
    assert mrr_at_k(retrieved, ["other"], 3) == pytest.approx(1 / 3)


def test_metrics_reject_non_positive_k_and_empty_gold() -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recall_at_k(["a"], ["a"], 0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        hit_at_k(["a"], ["a"], -1)
    assert recall_at_k(["a"], [], 3) == 0.0
    assert hit_at_k(["a"], [], 3) == 0.0
    assert mrr_at_k(["a"], [], 3) == 0.0


def test_latency_percentiles_nearest_rank() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = latency_percentiles(values)
    assert stats["p50_ms"] == 30.0
    assert stats["p95_ms"] == 50.0
    assert latency_percentiles([]) == {"p50_ms": 0.0, "p95_ms": 0.0}
    with pytest.raises(ValueError, match="finite and non-negative"):
        latency_percentiles([1.0, float("nan")])


def test_golden_queries_have_two_sections_and_profile_filters() -> None:
    golden = load_golden_queries(GOLDEN_PATH)
    assert 15 <= len(golden["retrieval"]) <= 20
    assert 8 <= len(golden["mcp"]) <= 10
    full_cases = cases_for_profile(golden["retrieval"], "full")
    ci_cases = cases_for_profile(golden["retrieval"], "ci")
    assert len(full_cases) >= 15
    assert 6 <= len(ci_cases) <= len(full_cases)
    checks = {case["check"] for case in golden["mcp"]}
    assert "search_schema_and_citations" in checks
    assert "readonly_guardrail" in checks
    assert "prediction_monotonicity" in checks
    tools = {case.get("tool") for case in golden["mcp"] if case.get("tool")}
    assert tools >= {
        "search_flood_knowledge",
        "get_sensor_vulnerability",
        "get_drainage_hotspots",
        "get_borough_summary",
        "predict_storm_flood_risk",
    }


def test_relevance_matching_selects_gold_docs() -> None:
    corpus = [
        _doc("sensor:Q1", metadata={"event_count": 9}),
        _doc("sensor:Q2", metadata={"event_count": 3}, title="Other Queens sensor"),
        _doc(
            "hotspot:Brooklyn:hoyt",
            doc_type="drainage_hotspot",
            borough="Brooklyn",
            title="100 HOYT STREET Brooklyn hotspot",
            content="Repeat NYC 311 drainage hotspot at 100 HOYT STREET, Brooklyn",
            source_table="marts.mart_temporary_fix_hotspots",
            metadata={"temporary_fix_score": 80.0},
        ),
        _doc(
            "borough:Queens",
            doc_type="borough_summary",
            title="Queens borough flood versus NYC 311 drainage summary",
            content="Queens borough summary",
            source_table="marts.mart_borough_flood_vs_311",
        ),
    ]
    queens = {
        "expected_doc_types": ["sensor_profile"],
        "expected_borough": "Queens",
        "expected_doc_id_prefixes": ["sensor:"],
        "expected_keywords": ["Queens", "flood"],
        "keyword_match": "all",
    }
    assert document_matches_relevance(corpus[0], queens) is True
    assert relevant_doc_ids(corpus, queens) == ["sensor:Q1", "sensor:Q2"]
    hotspot = {
        "expected_doc_types": ["drainage_hotspot"],
        "expected_borough": "Brooklyn",
        "expected_keywords": ["Hoyt"],
        "keyword_match": "any",
    }
    assert relevant_doc_ids(corpus, hotspot) == ["hotspot:Brooklyn:hoyt"]
    borough = {"expected_doc_ids": ["borough:Queens"]}
    assert relevant_doc_ids(corpus, borough) == ["borough:Queens"]


def test_score_retrieval_run_combines_metrics() -> None:
    scores = score_retrieval_run(["a", "gold", "b"], ["gold"], 5)
    assert scores["hit_at_1"] == 0.0
    assert scores["hit_at_k"] == 1.0
    assert scores["mrr_at_k"] == pytest.approx(0.5)
    assert scores["recall_at_k"] == 1.0


def test_quality_gates_pass_and_fail() -> None:
    passing = {
        "retrieval": {"hybrid": {"recall_at_k": 0.80, "mrr_at_k": 0.70}},
        "groundedness": 1.0,
    }
    failing = {
        "retrieval": {"hybrid": {"recall_at_k": 0.10, "mrr_at_k": 0.20}},
        "groundedness": 0.5,
    }
    assert (
        evaluate_quality_gates(
            passing,
            min_hybrid_recall=0.50,
            min_hybrid_mrr=0.50,
            min_groundedness=1.0,
        )
        == []
    )
    failures = evaluate_quality_gates(
        failing,
        min_hybrid_recall=0.50,
        min_hybrid_mrr=0.50,
        min_groundedness=1.0,
    )
    assert len(failures) == 3
    report_ok = build_report(
        profile="ci",
        corpus_docs=12,
        retrieval={"evaluated": 4, "skipped": [], "modes": passing["retrieval"], "cases": []},
        mcp={
            "total": 10,
            "passed": 10,
            "checks": [],
            "groundedness": 1.0,
            "citation_integrity": 1.0,
            "monotonicity_passed": True,
            "readonly_passed": True,
        },
        min_hybrid_recall=0.50,
        min_hybrid_mrr=0.50,
        min_groundedness=1.0,
    )
    report_bad = build_report(
        profile="ci",
        corpus_docs=12,
        retrieval={"evaluated": 4, "skipped": [], "modes": failing["retrieval"], "cases": []},
        mcp={
            "total": 10,
            "passed": 5,
            "checks": [],
            "groundedness": 0.5,
            "citation_integrity": 0.5,
            "monotonicity_passed": False,
            "readonly_passed": False,
        },
        min_hybrid_recall=0.50,
        min_hybrid_mrr=0.50,
        min_groundedness=1.0,
    )
    assert report_ok["gates_passed"] is True
    assert report_bad["gates_passed"] is False


def test_main_exit_codes_follow_quality_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import run_evals as run_evals_module

    def fake_run(args: Any) -> dict[str, Any]:
        passed = args.min_hybrid_recall <= 0.5
        return {
            "profile": args.profile,
            "corpus_docs": 10,
            "retrieval_cases": 2,
            "mcp_checks": 2,
            "mcp_passed": 2 if passed else 0,
            "retrieval_modes": {
                "vector": {},
                "lexical": {},
                "hybrid": {"recall_at_k": 0.9, "mrr_at_k": 0.9, "hit_at_k": 1.0, "hit_at_1": 1.0},
            },
            "groundedness": 1.0 if passed else 0.0,
            "citation_integrity": 1.0,
            "monotonicity_passed": True,
            "readonly_passed": True,
            "gates_passed": passed,
            "gate_failures": [] if passed else ["forced failure"],
        }

    monkeypatch.setattr(run_evals_module, "run_evals", fake_run)
    assert run_evals_module.main(["--profile", "ci", "--min-hybrid-recall", "0.50"]) == 0
    assert run_evals_module.main(["--profile", "ci", "--min-hybrid-recall", "0.95"]) == 1


def test_citation_integrity_requires_verbatim_corpus_match() -> None:
    corpus = {
        "sensor:Q1": _doc("sensor:Q1"),
        "borough:Queens": _doc(
            "borough:Queens",
            doc_type="borough_summary",
            source_table="marts.mart_borough_flood_vs_311",
            title="Queens borough summary",
            content="Queens",
        ),
    }
    good_hit = {
        "doc_id": "sensor:Q1",
        "doc_type": "sensor_profile",
        "title": "Queens FloodNet sensor",
        "borough": "Queens",
        "source_table": "marts.mart_sensor_vulnerability",
        "rrf_score": 0.03,
        "snippet": "Queens flood events",
    }
    assert check_search_citations([good_hit], corpus) == []
    missing = dict(good_hit, doc_id="sensor:missing")
    errors = check_search_citations([missing], corpus)
    assert any("not in ai.knowledge_documents" in error for error in errors)
    mismatched = dict(good_hit, source_table="marts.wrong", borough="Brooklyn")
    mismatch_errors = check_search_citations([mismatched], corpus)
    assert any("source_table" in error for error in mismatch_errors)
    assert any("borough" in error for error in mismatch_errors)


def test_prediction_bounds_and_monotonicity() -> None:
    storm = [
        {
            "sensor_id": "Q1",
            "sensor_name": "Q1",
            "borough": "Queens",
            "calibrated_risk_pct": 62.5,
            "calibrated_flood_probability": 0.625,
            "rank": 1,
        }
    ]
    dry = [
        {
            "sensor_id": "Q1",
            "sensor_name": "Q1",
            "borough": "Queens",
            "calibrated_risk_pct": 11.0,
            "calibrated_flood_probability": 0.11,
            "rank": 1,
        }
    ]
    assert check_prediction_bounds(storm) == []
    assert storm_risk_is_monotonic(storm, dry) is True
    assert storm_risk_is_monotonic(dry, storm) is False
    bad = [dict(storm[0], calibrated_risk_pct=float("nan"))]
    assert any("NaN" in error for error in check_prediction_bounds(bad))
    out_of_range = [dict(storm[0], calibrated_risk_pct=140.0)]
    assert any("outside [0, 100]" in error for error in check_prediction_bounds(out_of_range))
    with pytest.raises(ValueError, match="NaN"):
        mean_predicted_risk(bad)


def test_readonly_guardrail_requires_readonly_sql_transaction() -> None:
    def raises_readonly() -> None:
        raise ReadOnlySqlTransaction("cannot execute CREATE TABLE in a read-only transaction")

    def allows_write() -> None:
        return None

    passed, detail = check_readonly_write(raises_readonly)
    assert passed is True
    assert detail == "ReadOnlySqlTransaction"
    failed, fail_detail = check_readonly_write(allows_write)
    assert failed is False
    assert fail_detail == "write succeeded"


def test_json_report_serialization_and_scorecard(tmp_path: Path) -> None:
    report = build_report(
        profile="full",
        corpus_docs=27390,
        retrieval={
            "evaluated": 16,
            "skipped": [],
            "cases": [],
            "modes": {
                "vector": {
                    "recall_at_k": 0.5,
                    "hit_at_1": 0.4,
                    "hit_at_k": 0.7,
                    "mrr_at_k": 0.5,
                    "p50_ms": 12.0,
                    "p95_ms": 20.0,
                },
                "lexical": {
                    "recall_at_k": 0.6,
                    "hit_at_1": 0.5,
                    "hit_at_k": 0.8,
                    "mrr_at_k": 0.6,
                    "p50_ms": 8.0,
                    "p95_ms": 15.0,
                },
                "hybrid": {
                    "recall_at_k": 0.7,
                    "hit_at_1": 0.6,
                    "hit_at_k": 0.9,
                    "mrr_at_k": 0.7,
                    "p50_ms": 18.0,
                    "p95_ms": 30.0,
                },
            },
        },
        mcp={
            "total": 10,
            "passed": 10,
            "checks": [],
            "groundedness": 1.0,
            "citation_integrity": 1.0,
            "monotonicity_passed": True,
            "readonly_passed": True,
        },
        min_hybrid_recall=0.50,
        min_hybrid_mrr=0.50,
        min_groundedness=1.0,
    )
    encoded = serialize_report(report)
    decoded = json.loads(encoded)
    assert decoded["corpus_docs"] == 27390
    assert decoded["retrieval_modes"]["hybrid"]["recall_at_k"] == 0.7
    output = tmp_path / "eval_report.json"
    output.write_text(encoded, encoding="utf-8")
    assert json.loads(output.read_text(encoding="utf-8"))["gates_passed"] is True
    scorecard = format_scorecard(report)
    assert "| hybrid |" in scorecard
    assert "Recall@5" in scorecard
    assert "groundedness" in scorecard
