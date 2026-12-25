"""Run retrieval and MCP groundedness evals against the FloodNet warehouse.

Examples::

    python -m evals.run_evals --profile full
    python -m evals.run_evals --profile ci --output eval_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.errors import ReadOnlySqlTransaction
from psycopg.rows import dict_row

from ai.config import DOC_TYPES
from ai.embeddings import get_embedder
from ai.hybrid_search import SEARCH_MODES, SearchResult, connect, search_documents
from evals.metrics import (
    capped_recall_at_k,
    hit_at_k,
    latency_percentiles,
    mrr_at_k,
)
from mcp_server.db import connect_readonly, session_is_read_only
from mcp_server.server import (
    get_borough_summary,
    get_drainage_hotspots,
    get_sensor_vulnerability,
    predict_storm_flood_risk,
    search_flood_knowledge,
    warehouse_summary_resource,
)

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "golden_queries.json"
PROFILES = ("full", "ci")
DEFAULT_TOP_K = 5
DEFAULT_MIN_HYBRID_RECALL = 0.50
DEFAULT_MIN_HYBRID_MRR = 0.50
DEFAULT_MIN_GROUNDEDNESS = 1.0

SEARCH_HIT_FIELDS = (
    "doc_id",
    "doc_type",
    "title",
    "borough",
    "source_table",
    "rrf_score",
    "snippet",
)
SENSOR_FIELDS = (
    "sensor_id",
    "sensor_name",
    "borough",
    "event_count",
    "vulnerability_score",
    "vulnerability_rank",
)
HOTSPOT_FIELDS = (
    "normalized_location_key",
    "sample_address",
    "borough",
    "total_tickets",
    "temporary_fix_score",
    "temporary_fix_rank",
)
BOROUGH_FIELDS = (
    "borough",
    "floodnet_sensor_count",
    "total_flood_events",
    "total_311_drainage_tickets",
    "temporary_fix_hotspot_count",
)
PREDICTION_FIELDS = (
    "sensor_id",
    "sensor_name",
    "borough",
    "calibrated_risk_pct",
    "calibrated_flood_probability",
    "rank",
)

CORPUS_SQL = """
SELECT doc_id, doc_type, title, content, borough, source_table, metadata
FROM ai.knowledge_documents
ORDER BY doc_id
"""


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    doc_type: str
    title: str
    content: str
    borough: str | None
    source_table: str
    metadata: dict[str, Any]


def load_golden_queries(path: Path | None = None) -> dict[str, Any]:
    golden_path = path or DEFAULT_GOLDEN_PATH
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("retrieval"), list) or not isinstance(payload.get("mcp"), list):
        raise ValueError("golden queries must contain retrieval and mcp lists")
    return payload


def cases_for_profile(cases: Sequence[Mapping[str, Any]], profile: str) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for case in cases:
        profiles = case.get("profiles") or list(PROFILES)
        if profile in profiles:
            selected.append(dict(case))
    return selected


def _metadata(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        parsed = json.loads(value)
        return dict(parsed) if isinstance(parsed, dict) else {}
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def load_corpus(conn: psycopg.Connection[Any]) -> list[CorpusDocument]:
    with conn.cursor() as cur:
        cur.execute(CORPUS_SQL)
        rows = list(cur.fetchall())
    documents: list[CorpusDocument] = []
    for row in rows:
        documents.append(
            CorpusDocument(
                doc_id=str(row["doc_id"]),
                doc_type=str(row["doc_type"]),
                title=str(row["title"] or ""),
                content=str(row["content"] or ""),
                borough=None if row.get("borough") is None else str(row["borough"]),
                source_table=str(row["source_table"]),
                metadata=_metadata(row.get("metadata")),
            )
        )
    return documents


def _keyword_hits(text: str, keywords: Sequence[str], mode: str) -> bool:
    haystack = text.lower()
    needles = [str(keyword).lower() for keyword in keywords if str(keyword).strip()]
    if not needles:
        return True
    if mode == "all":
        return all(needle in haystack for needle in needles)
    return any(needle in haystack for needle in needles)


def document_matches_relevance(document: CorpusDocument, relevance: Mapping[str, Any]) -> bool:
    expected_ids = relevance.get("expected_doc_ids")
    if expected_ids and document.doc_id not in {str(item) for item in expected_ids}:
        return False
    prefixes = relevance.get("expected_doc_id_prefixes") or []
    if prefixes and not any(document.doc_id.startswith(str(prefix)) for prefix in prefixes):
        return False
    expected_types = relevance.get("expected_doc_types") or []
    if expected_types and document.doc_type not in {str(item) for item in expected_types}:
        return False
    expected_borough = relevance.get("expected_borough")
    if expected_borough:
        allowed = (
            {str(expected_borough)}
            if isinstance(expected_borough, str)
            else {str(item) for item in expected_borough}
        )
        if document.borough not in allowed:
            return False
    keywords = relevance.get("expected_keywords") or []
    match_mode = str(relevance.get("keyword_match") or "any")
    blob = f"{document.title} {document.content} {document.doc_id} {document.borough or ''}"
    if keywords and not _keyword_hits(blob, keywords, match_mode):
        return False
    return True


def relevant_doc_ids(
    corpus: Sequence[CorpusDocument],
    relevance: Mapping[str, Any],
) -> list[str]:
    return [
        document.doc_id
        for document in corpus
        if document_matches_relevance(document, relevance)
    ]


def score_retrieval_run(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> dict[str, float]:
    return {
        "recall_at_k": capped_recall_at_k(retrieved_ids, relevant_ids, k),
        "hit_at_k": hit_at_k(retrieved_ids, relevant_ids, k),
        "mrr_at_k": mrr_at_k(retrieved_ids, relevant_ids, k),
        "hit_at_1": hit_at_k(retrieved_ids, relevant_ids, 1),
    }


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _finite_number(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def check_required_fields(row: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
    missing: list[str] = []
    for field in fields:
        if field not in row or not _non_empty(row.get(field)):
            missing.append(field)
    return missing


def check_search_citations(
    hits: Sequence[Mapping[str, Any]],
    corpus_by_id: Mapping[str, CorpusDocument],
) -> list[str]:
    errors: list[str] = []
    if not hits:
        return ["search_flood_knowledge returned no hits"]
    for hit in hits:
        missing = check_required_fields(hit, SEARCH_HIT_FIELDS)
        if missing:
            errors.append(f"hit missing fields {missing}: {hit.get('doc_id')}")
            continue
        doc_id = str(hit["doc_id"])
        document = corpus_by_id.get(doc_id)
        if document is None:
            errors.append(f"citation {doc_id} is not in ai.knowledge_documents")
            continue
        if str(hit.get("source_table")) != document.source_table:
            errors.append(
                f"citation {doc_id} source_table {hit.get('source_table')!r} "
                f"!= corpus {document.source_table!r}"
            )
        hit_borough = hit.get("borough")
        if (None if hit_borough is None else str(hit_borough)) != document.borough:
            errors.append(
                f"citation {doc_id} borough {hit_borough!r} != corpus {document.borough!r}"
            )
        if str(hit.get("doc_type")) != document.doc_type:
            errors.append(
                f"citation {doc_id} doc_type {hit.get('doc_type')!r} != corpus {document.doc_type!r}"
            )
        if document.doc_type not in DOC_TYPES:
            errors.append(f"citation {doc_id} has unknown doc_type {document.doc_type}")
    return errors


def check_prediction_bounds(predictions: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    if not predictions:
        return ["predict_storm_flood_risk returned no predictions"]
    for row in predictions:
        missing = check_required_fields(row, PREDICTION_FIELDS)
        if missing:
            errors.append(f"prediction missing fields {missing}")
            continue
        risk = row.get("calibrated_risk_pct")
        probability = row.get("calibrated_flood_probability")
        if not _finite_number(risk) or not _finite_number(probability):
            errors.append(f"prediction for {row.get('sensor_id')} has NaN or non-numeric risk")
            continue
        risk_pct = float(risk)
        proba = float(probability)
        if risk_pct < 0.0 or risk_pct > 100.0:
            errors.append(f"calibrated_risk_pct {risk_pct} is outside [0, 100]")
        if proba < 0.0 or proba > 1.0:
            errors.append(f"calibrated_flood_probability {proba} is outside [0, 1]")
    return errors


def mean_predicted_risk(predictions: Sequence[Mapping[str, Any]]) -> float:
    values = [float(row["calibrated_risk_pct"]) for row in predictions]
    if not values:
        raise ValueError("cannot average an empty prediction list")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("prediction list contains NaN or infinite risk")
    return float(sum(values) / len(values))


def storm_risk_is_monotonic(
    storm_predictions: Sequence[Mapping[str, Any]],
    dry_predictions: Sequence[Mapping[str, Any]],
) -> bool:
    return mean_predicted_risk(storm_predictions) > mean_predicted_risk(dry_predictions)


def check_readonly_write(execute_write: Callable[[], None]) -> tuple[bool, str]:
    try:
        execute_write()
    except ReadOnlySqlTransaction as exc:
        return True, type(exc).__name__
    except Exception as exc:  # pragma: no cover - unexpected driver wrapping
        if type(exc).__name__ == "ReadOnlySqlTransaction":
            return True, type(exc).__name__
        return False, f"{type(exc).__name__}: {exc}"
    return False, "write succeeded"


def evaluate_quality_gates(
    summary: Mapping[str, Any],
    *,
    min_hybrid_recall: float,
    min_hybrid_mrr: float,
    min_groundedness: float,
) -> list[str]:
    failures: list[str] = []
    hybrid = (summary.get("retrieval") or {}).get("hybrid") or {}
    recall = float(hybrid.get("recall_at_k") or 0.0)
    mrr = float(hybrid.get("mrr_at_k") or 0.0)
    groundedness = float(summary.get("groundedness") or 0.0)
    if recall < min_hybrid_recall:
        failures.append(
            f"hybrid Recall@k {recall:.4f} < min {min_hybrid_recall:.4f}"
        )
    if mrr < min_hybrid_mrr:
        failures.append(f"hybrid MRR@k {mrr:.4f} < min {min_hybrid_mrr:.4f}")
    if groundedness < min_groundedness:
        failures.append(
            f"groundedness {groundedness:.4f} < min {min_groundedness:.4f}"
        )
    return failures


def format_scorecard(report: Mapping[str, Any]) -> str:
    retrieval = report.get("retrieval_modes") or {}
    lines = [
        "# FloodNet eval scorecard",
        "",
        f"- profile: `{report.get('profile')}`",
        f"- corpus_docs: `{report.get('corpus_docs')}`",
        f"- retrieval_cases: `{report.get('retrieval_cases')}`",
        f"- mcp_checks: `{report.get('mcp_checks')}`",
        "",
        "| Mode | Recall@5 | Hit@1 | Hit@5 | MRR@5 | p50_ms | p95_ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in SEARCH_MODES:
        row = retrieval.get(mode) or {}
        lines.append(
            "| {mode} | {recall:.4f} | {hit1:.4f} | {hit5:.4f} | {mrr:.4f} | {p50:.2f} | {p95:.2f} |".format(
                mode=mode,
                recall=float(row.get("recall_at_k") or 0.0),
                hit1=float(row.get("hit_at_1") or 0.0),
                hit5=float(row.get("hit_at_k") or 0.0),
                mrr=float(row.get("mrr_at_k") or 0.0),
                p50=float(row.get("p50_ms") or 0.0),
                p95=float(row.get("p95_ms") or 0.0),
            )
        )
    lines.extend(
        [
            "",
            f"- groundedness: `{float(report.get('groundedness') or 0.0):.4f}` "
            f"({report.get('mcp_passed')}/{report.get('mcp_checks')} checks)",
            f"- citation_integrity: `{float(report.get('citation_integrity') or 0.0):.4f}`",
            f"- monotonicity: `{report.get('monotonicity_passed')}`",
            f"- readonly_guardrail: `{report.get('readonly_passed')}`",
            f"- gates_passed: `{report.get('gates_passed')}`",
        ]
    )
    failures = report.get("gate_failures") or []
    if failures:
        lines.append("- gate_failures:")
        for failure in failures:
            lines.append(f"  - {failure}")
    return "\n".join(lines)


def serialize_report(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, default=str)


def _run_search_case(
    conn: psycopg.Connection[Any],
    embedder: Any,
    case: Mapping[str, Any],
    mode: str,
) -> tuple[list[SearchResult], float]:
    started = time.perf_counter()
    results = search_documents(
        conn,
        str(case["query"]),
        embedder,
        mode=mode,
        top_k=int(case.get("top_k") or DEFAULT_TOP_K),
        borough=case.get("borough"),
        doc_type=case.get("doc_type"),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return results, elapsed_ms


def evaluate_retrieval(
    conn: psycopg.Connection[Any],
    embedder: Any,
    cases: Sequence[Mapping[str, Any]],
    corpus: Sequence[CorpusDocument],
    *,
    profile: str,
) -> dict[str, Any]:
    per_mode: dict[str, dict[str, list[float]]] = {
        mode: {
            "recall_at_k": [],
            "hit_at_k": [],
            "hit_at_1": [],
            "mrr_at_k": [],
            "latency_ms": [],
        }
        for mode in SEARCH_MODES
    }
    case_reports: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for case in cases:
        relevance = dict(case.get("relevance") or {})
        gold = relevant_doc_ids(corpus, relevance)
        if not gold:
            skip = bool(relevance.get("skip_if_no_relevant")) or profile == "ci"
            detail = {
                "id": case.get("id"),
                "reason": "no relevant documents in corpus",
                "skipped": skip,
            }
            if skip:
                skipped.append(detail)
                continue
            raise RuntimeError(
                f"retrieval case {case.get('id')} has no relevant documents in the corpus"
            )
        k = int(case.get("top_k") or DEFAULT_TOP_K)
        mode_scores: dict[str, Any] = {}
        for mode in SEARCH_MODES:
            results, elapsed_ms = _run_search_case(conn, embedder, case, mode)
            retrieved = [result.doc_id for result in results]
            scores = score_retrieval_run(retrieved, gold, k)
            per_mode[mode]["recall_at_k"].append(scores["recall_at_k"])
            per_mode[mode]["hit_at_k"].append(scores["hit_at_k"])
            per_mode[mode]["hit_at_1"].append(scores["hit_at_1"])
            per_mode[mode]["mrr_at_k"].append(scores["mrr_at_k"])
            per_mode[mode]["latency_ms"].append(elapsed_ms)
            mode_scores[mode] = {
                **scores,
                "latency_ms": elapsed_ms,
                "retrieved_ids": retrieved,
            }
        case_reports.append(
            {
                "id": case.get("id"),
                "query": case.get("query"),
                "gold_ids": gold,
                "modes": mode_scores,
            }
        )

    summary = {}
    for mode in SEARCH_MODES:
        latency = latency_percentiles(per_mode[mode]["latency_ms"])
        summary[mode] = {
            "recall_at_k": _mean(per_mode[mode]["recall_at_k"]),
            "hit_at_k": _mean(per_mode[mode]["hit_at_k"]),
            "hit_at_1": _mean(per_mode[mode]["hit_at_1"]),
            "mrr_at_k": _mean(per_mode[mode]["mrr_at_k"]),
            **latency,
            "queries": len(per_mode[mode]["recall_at_k"]),
        }
    return {
        "cases": case_reports,
        "skipped": skipped,
        "modes": summary,
        "evaluated": len(case_reports),
    }


def _invoke_mcp_tool(tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
    dispatch = {
        "search_flood_knowledge": search_flood_knowledge,
        "get_sensor_vulnerability": get_sensor_vulnerability,
        "get_drainage_hotspots": get_drainage_hotspots,
        "get_borough_summary": get_borough_summary,
        "predict_storm_flood_risk": predict_storm_flood_risk,
    }
    if tool not in dispatch:
        raise ValueError(f"unknown MCP tool {tool}")
    return dispatch[tool](**dict(args))


def evaluate_mcp_checks(
    cases: Sequence[Mapping[str, Any]],
    corpus: Sequence[CorpusDocument],
) -> dict[str, Any]:
    corpus_by_id = {document.doc_id: document for document in corpus}
    results: list[dict[str, Any]] = []
    citation_checks = 0
    citation_passes = 0
    monotonicity_passed = None
    readonly_passed = None

    for case in cases:
        check = str(case.get("check"))
        errors: list[str] = []
        payload: Any = None
        try:
            if check == "search_schema_and_citations":
                payload = _invoke_mcp_tool(str(case["tool"]), case.get("args") or {})
                hits = list(payload.get("hits") or [])
                citation_checks += 1
                cite_errors = check_search_citations(hits, corpus_by_id)
                if cite_errors:
                    errors.extend(cite_errors)
                else:
                    citation_passes += 1
                if int(payload.get("hit_count") or 0) < 1:
                    errors.append("search hit_count is 0")
            elif check == "sensor_vulnerability_schema":
                payload = _invoke_mcp_tool(str(case["tool"]), case.get("args") or {})
                rows = list(payload.get("sensors") or [])
                if not rows:
                    errors.append("get_sensor_vulnerability returned no rows")
                for row in rows:
                    missing = check_required_fields(row, SENSOR_FIELDS)
                    if missing:
                        errors.append(f"sensor row missing {missing}")
                    elif not _finite_number(row.get("vulnerability_score")):
                        errors.append("vulnerability_score is not numeric")
            elif check == "drainage_hotspots_schema":
                payload = _invoke_mcp_tool(str(case["tool"]), case.get("args") or {})
                rows = list(payload.get("hotspots") or [])
                if not rows:
                    errors.append("get_drainage_hotspots returned no rows")
                for row in rows:
                    missing = check_required_fields(row, HOTSPOT_FIELDS)
                    if missing:
                        errors.append(f"hotspot row missing {missing}")
            elif check == "borough_summary_schema":
                payload = _invoke_mcp_tool(str(case["tool"]), case.get("args") or {})
                rows = list(payload.get("boroughs") or [])
                if not rows:
                    errors.append("get_borough_summary returned no rows")
                for row in rows:
                    missing = check_required_fields(row, BOROUGH_FIELDS)
                    if missing:
                        errors.append(f"borough row missing {missing}")
            elif check == "prediction_bounds":
                payload = _invoke_mcp_tool(str(case["tool"]), case.get("args") or {})
                errors.extend(check_prediction_bounds(payload.get("predictions") or []))
            elif check == "prediction_monotonicity":
                storm = _invoke_mcp_tool("predict_storm_flood_risk", case.get("storm") or {})
                dry = _invoke_mcp_tool("predict_storm_flood_risk", case.get("dry") or {})
                storm_preds = list(storm.get("predictions") or [])
                dry_preds = list(dry.get("predictions") or [])
                errors.extend(check_prediction_bounds(storm_preds))
                errors.extend(check_prediction_bounds(dry_preds))
                payload = {
                    "storm_mean_risk_pct": None,
                    "dry_mean_risk_pct": None,
                    "storm": storm,
                    "dry": dry,
                }
                if not errors:
                    storm_mean = mean_predicted_risk(storm_preds)
                    dry_mean = mean_predicted_risk(dry_preds)
                    payload["storm_mean_risk_pct"] = storm_mean
                    payload["dry_mean_risk_pct"] = dry_mean
                    monotonicity_passed = storm_mean > dry_mean
                    if not monotonicity_passed:
                        errors.append(
                            f"storm mean risk {storm_mean:.4f} is not strictly higher "
                            f"than dry mean risk {dry_mean:.4f}"
                        )
                else:
                    monotonicity_passed = False
            elif check == "warehouse_summary_resource":
                payload = json.loads(warehouse_summary_resource())
                if payload.get("read_only") is not True:
                    errors.append("warehouse summary is not marked read_only")
                tables = payload.get("tables") or []
                if not tables:
                    errors.append("warehouse summary has no tables")
                available = [table for table in tables if table.get("available")]
                if not available:
                    errors.append("warehouse summary has no available tables")
                knowledge = next(
                    (
                        table
                        for table in tables
                        if table.get("table") == "ai.knowledge_documents"
                    ),
                    None,
                )
                if knowledge is None or int(knowledge.get("row_count") or 0) < 1:
                    errors.append("ai.knowledge_documents is missing or empty")
            elif check == "readonly_guardrail":
                with connect_readonly() as conn:
                    if not session_is_read_only(conn):
                        errors.append("MCP session is not read-only")

                    def _write() -> None:
                        with conn.cursor() as cur:
                            cur.execute("CREATE TEMP TABLE eval_write_probe (id integer)")

                    passed, detail = check_readonly_write(_write)
                    readonly_passed = passed
                    payload = {"error": detail}
                    if not passed:
                        errors.append(f"read-only guardrail failed: {detail}")
                    elif detail != "ReadOnlySqlTransaction":
                        errors.append(
                            f"write raised {detail}, expected ReadOnlySqlTransaction"
                        )
            else:
                errors.append(f"unknown check {check}")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        results.append(
            {
                "id": case.get("id"),
                "check": check,
                "passed": not errors,
                "errors": errors,
                "payload": payload,
            }
        )

    passed = sum(1 for item in results if item["passed"])
    total = len(results)
    return {
        "checks": results,
        "passed": passed,
        "total": total,
        "groundedness": 0.0 if total == 0 else passed / total,
        "citation_integrity": (
            0.0 if citation_checks == 0 else citation_passes / citation_checks
        ),
        "monotonicity_passed": bool(monotonicity_passed),
        "readonly_passed": bool(readonly_passed),
    }


def build_report(
    *,
    profile: str,
    corpus_docs: int,
    retrieval: Mapping[str, Any],
    mcp: Mapping[str, Any],
    min_hybrid_recall: float,
    min_hybrid_mrr: float,
    min_groundedness: float,
) -> dict[str, Any]:
    summary = {
        "retrieval": retrieval.get("modes") or {},
        "groundedness": mcp.get("groundedness") or 0.0,
    }
    failures = evaluate_quality_gates(
        summary,
        min_hybrid_recall=min_hybrid_recall,
        min_hybrid_mrr=min_hybrid_mrr,
        min_groundedness=min_groundedness,
    )
    return {
        "profile": profile,
        "corpus_docs": corpus_docs,
        "retrieval_cases": retrieval.get("evaluated") or 0,
        "retrieval_skipped": retrieval.get("skipped") or [],
        "retrieval_modes": retrieval.get("modes") or {},
        "retrieval_details": retrieval.get("cases") or [],
        "mcp_checks": mcp.get("total") or 0,
        "mcp_passed": mcp.get("passed") or 0,
        "mcp_details": mcp.get("checks") or [],
        "groundedness": mcp.get("groundedness") or 0.0,
        "citation_integrity": mcp.get("citation_integrity") or 0.0,
        "monotonicity_passed": mcp.get("monotonicity_passed"),
        "readonly_passed": mcp.get("readonly_passed"),
        "gates": {
            "min_hybrid_recall": min_hybrid_recall,
            "min_hybrid_mrr": min_hybrid_mrr,
            "min_groundedness": min_groundedness,
        },
        "gate_failures": failures,
        "gates_passed": not failures,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FloodNet hybrid RAG and MCP groundedness evals.",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="full",
        help="full uses the local warehouse corpus; ci uses the bounded Actions fixture.",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="Path to golden_queries.json.",
    )
    parser.add_argument(
        "--min-hybrid-recall",
        type=float,
        default=DEFAULT_MIN_HYBRID_RECALL,
        help=f"Fail if mean hybrid Recall@k is below this value (default: {DEFAULT_MIN_HYBRID_RECALL}).",
    )
    parser.add_argument(
        "--min-hybrid-mrr",
        type=float,
        default=DEFAULT_MIN_HYBRID_MRR,
        help=f"Fail if mean hybrid MRR@k is below this value (default: {DEFAULT_MIN_HYBRID_MRR}).",
    )
    parser.add_argument(
        "--min-groundedness",
        type=float,
        default=DEFAULT_MIN_GROUNDEDNESS,
        help=f"Fail if MCP groundedness pass rate is below this value (default: {DEFAULT_MIN_GROUNDEDNESS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the machine-readable JSON report.",
    )
    parser.add_argument("--provider", default=None, help="Embedding provider: local or openai.")
    return parser.parse_args(argv)


def run_evals(args: argparse.Namespace) -> dict[str, Any]:
    golden = load_golden_queries(args.golden)
    retrieval_cases = cases_for_profile(golden["retrieval"], args.profile)
    mcp_cases = cases_for_profile(golden["mcp"], args.profile)
    embedder = get_embedder(args.provider)
    with connect() as conn:
        corpus = load_corpus(conn)
        retrieval = evaluate_retrieval(
            conn,
            embedder,
            retrieval_cases,
            corpus,
            profile=args.profile,
        )
    mcp = evaluate_mcp_checks(mcp_cases, corpus)
    return build_report(
        profile=args.profile,
        corpus_docs=len(corpus),
        retrieval=retrieval,
        mcp=mcp,
        min_hybrid_recall=args.min_hybrid_recall,
        min_hybrid_mrr=args.min_hybrid_mrr,
        min_groundedness=args.min_groundedness,
    )


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    report = run_evals(args)
    print(format_scorecard(report))
    if args.output is not None:
        args.output.write_text(serialize_report(report) + "\n", encoding="utf-8")
        print(f"wrote_report path={args.output}")
    return 0 if report["gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
