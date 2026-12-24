"""Hybrid pgvector + Postgres full-text search with Reciprocal Rank Fusion."""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from ai.config import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_WEIGHT,
    DOC_TYPES,
    SNIPPET_CHARS,
)
from ai.embeddings import Embedder, format_vector_literal, get_embedder
from ai.schema import ensure_ai_schema
from ingestion.socrata_extract import load_database_config

LOGGER = logging.getLogger("ai.hybrid_search")

SEARCH_MODES = ("vector", "lexical", "hybrid")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    doc_type: str
    title: str
    borough: str | None
    source_table: str
    rrf_score: float
    vector_rank: int | None
    lexical_rank: int | None
    snippet: str
    metadata: dict[str, Any]


def lexical_fallback_query(query: str) -> str:
    """Build a websearch OR query so natural-language questions still hit GIN."""
    tokens = _TOKEN_RE.findall(query)
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(token)
    return " OR ".join(unique)


def snippet_from_content(content: str, limit: int = SNIPPET_CHARS) -> str:
    text = " ".join((content or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def reciprocal_rank_fusion(
    vector_ranks: Mapping[str, int],
    lexical_ranks: Mapping[str, int],
    *,
    k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
) -> list[tuple[str, float]]:
    """Fuse 1-based ranks with weighted Reciprocal Rank Fusion.

    Documents missing from one list simply omit that list's contribution.
    Ties break by better vector rank, then better lexical rank, then doc_id.
    """
    if k < 0:
        raise ValueError("RRF k must be >= 0")
    fused: list[tuple[str, float, int, int, str]] = []
    for doc_id in set(vector_ranks) | set(lexical_ranks):
        score = 0.0
        vector_rank = vector_ranks.get(doc_id)
        lexical_rank = lexical_ranks.get(doc_id)
        if vector_rank is not None:
            score += vector_weight / (k + vector_rank)
        if lexical_rank is not None:
            score += lexical_weight / (k + lexical_rank)
        fused.append(
            (
                doc_id,
                score,
                vector_rank if vector_rank is not None else 10**9,
                lexical_rank if lexical_rank is not None else 10**9,
                doc_id,
            )
        )
    fused.sort(key=lambda item: (-item[1], item[2], item[3], item[4]))
    return [(doc_id, score) for doc_id, score, *_ in fused]


VECTOR_SEARCH_SQL = """
SELECT
    doc_id,
    doc_type,
    title,
    borough,
    source_table,
    content,
    metadata,
    embedding <=> %(query_embedding)s::vector AS distance
FROM ai.knowledge_documents
WHERE (%(borough)s::text IS NULL OR borough = %(borough)s)
  AND (%(doc_type)s::text IS NULL OR doc_type = %(doc_type)s)
ORDER BY embedding <=> %(query_embedding)s::vector, doc_id
LIMIT %(candidate_k)s
"""

LEXICAL_SEARCH_SQL = """
SELECT
    doc_id,
    doc_type,
    title,
    borough,
    source_table,
    content,
    metadata,
    ts_rank_cd(content_tsv, websearch_to_tsquery('english', %(query)s)) AS lexical_score
FROM ai.knowledge_documents
WHERE (%(borough)s::text IS NULL OR borough = %(borough)s)
  AND (%(doc_type)s::text IS NULL OR doc_type = %(doc_type)s)
  AND content_tsv @@ websearch_to_tsquery('english', %(query)s)
ORDER BY lexical_score DESC, doc_id
LIMIT %(candidate_k)s
"""


def build_filter_params(
    *,
    borough: str | None,
    doc_type: str | None,
) -> dict[str, Any]:
    """Return filter bind values. SQL text stays constant and fully parameterized."""
    return {"borough": borough, "doc_type": doc_type}


def _row_to_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return {
        "doc_id": str(row["doc_id"]),
        "doc_type": str(row["doc_type"]),
        "title": str(row["title"]),
        "borough": row.get("borough"),
        "source_table": str(row["source_table"]),
        "content": str(row.get("content") or ""),
        "metadata": dict(metadata),
    }


def _fetch_ranked_rows(
    conn: psycopg.Connection[Any],
    sql: str,
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [_row_to_payload(row) for row in cur.fetchall()]


def search_documents(
    conn: psycopg.Connection[Any],
    query: str,
    embedder: Embedder,
    *,
    mode: str = "hybrid",
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    borough: str | None = None,
    doc_type: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
) -> list[SearchResult]:
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    if mode not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {SEARCH_MODES}")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer")
    if doc_type is not None and doc_type not in DOC_TYPES:
        raise ValueError(f"doc_type must be one of {DOC_TYPES}")

    filter_params = build_filter_params(borough=borough, doc_type=doc_type)
    candidate_limit = max(candidate_k, top_k)
    query_text = query.strip()

    vector_rows: list[dict[str, Any]] = []
    lexical_rows: list[dict[str, Any]] = []
    if mode in {"vector", "hybrid"}:
        query_embedding = embedder.embed_texts([query_text])[0]
        vector_params = {
            **filter_params,
            "query_embedding": format_vector_literal(query_embedding),
            "candidate_k": candidate_limit if mode == "hybrid" else top_k,
        }
        vector_rows = _fetch_ranked_rows(conn, VECTOR_SEARCH_SQL, vector_params)
    if mode in {"lexical", "hybrid"}:
        lexical_params = {
            **filter_params,
            "query": query_text,
            "candidate_k": candidate_limit if mode == "hybrid" else top_k,
        }
        lexical_rows = _fetch_ranked_rows(conn, LEXICAL_SEARCH_SQL, lexical_params)
        if not lexical_rows:
            fallback = lexical_fallback_query(query_text)
            if fallback and fallback != query_text:
                lexical_params = {**lexical_params, "query": fallback}
                lexical_rows = _fetch_ranked_rows(conn, LEXICAL_SEARCH_SQL, lexical_params)

    payloads = {row["doc_id"]: row for row in vector_rows}
    payloads.update({row["doc_id"]: row for row in lexical_rows})
    vector_ranks = {row["doc_id"]: index for index, row in enumerate(vector_rows, start=1)}
    lexical_ranks = {row["doc_id"]: index for index, row in enumerate(lexical_rows, start=1)}

    if mode == "vector":
        ordered_ids = [row["doc_id"] for row in vector_rows[:top_k]]
        scores = {
            doc_id: 1.0 / (rrf_k + vector_ranks[doc_id])
            for doc_id in ordered_ids
        }
    elif mode == "lexical":
        ordered_ids = [row["doc_id"] for row in lexical_rows[:top_k]]
        scores = {
            doc_id: 1.0 / (rrf_k + lexical_ranks[doc_id])
            for doc_id in ordered_ids
        }
    else:
        fused = reciprocal_rank_fusion(
            vector_ranks,
            lexical_ranks,
            k=rrf_k,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
        )
        ordered_ids = [doc_id for doc_id, _score in fused[:top_k]]
        scores = {doc_id: score for doc_id, score in fused}

    results: list[SearchResult] = []
    for doc_id in ordered_ids:
        payload = payloads[doc_id]
        results.append(
            SearchResult(
                doc_id=doc_id,
                doc_type=payload["doc_type"],
                title=payload["title"],
                borough=payload["borough"],
                source_table=payload["source_table"],
                rrf_score=float(scores[doc_id]),
                vector_rank=vector_ranks.get(doc_id),
                lexical_rank=lexical_ranks.get(doc_id),
                snippet=snippet_from_content(payload["content"]),
                metadata=payload["metadata"],
            )
        )
    return results


def connect() -> psycopg.Connection[Any]:
    config = load_database_config()
    return psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
        row_factory=dict_row,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the FloodNet RAG corpus with vector, lexical, or hybrid RRF ranking.",
    )
    parser.add_argument("--query", required=True, help="Natural-language search query.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of hits to return.")
    parser.add_argument(
        "--mode",
        choices=SEARCH_MODES,
        default="hybrid",
        help="Search mode: vector, lexical, or hybrid (default).",
    )
    parser.add_argument("--borough", default=None, help="Optional borough metadata filter.")
    parser.add_argument(
        "--doc-type",
        dest="doc_type",
        default=None,
        choices=DOC_TYPES,
        help="Optional document-type metadata filter.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=f"Candidates retrieved from each ranker before fusion (default: {DEFAULT_CANDIDATE_K}).",
    )
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF k constant (default: 60).")
    parser.add_argument("--vector-weight", type=float, default=DEFAULT_VECTOR_WEIGHT)
    parser.add_argument("--lexical-weight", type=float, default=DEFAULT_LEXICAL_WEIGHT)
    parser.add_argument("--provider", default=None, help="Embedding provider: local (default) or openai.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    return parser.parse_args(argv)


def format_results_text(query: str, mode: str, results: Sequence[SearchResult]) -> str:
    lines = [f"query={query!r} mode={mode} hits={len(results)}"]
    for index, result in enumerate(results, start=1):
        lines.append(
            f"{index}. {result.doc_id} | {result.doc_type} | {result.borough} | "
            f"rrf={result.rrf_score:.6f} vec_rank={result.vector_rank} lex_rank={result.lexical_rank}"
        )
        lines.append(f"   {result.title}")
        lines.append(f"   {result.snippet}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    embedder = get_embedder(args.provider)
    with connect() as conn:
        ensure_ai_schema(conn, dimension=embedder.dimension)
        conn.commit()
        results = search_documents(
            conn,
            args.query,
            embedder,
            mode=args.mode,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            borough=args.borough,
            doc_type=args.doc_type,
            rrf_k=args.rrf_k,
            vector_weight=args.vector_weight,
            lexical_weight=args.lexical_weight,
        )
    if args.json:
        print(json.dumps([asdict(result) for result in results], indent=2, default=str))
    else:
        print(format_results_text(args.query, args.mode, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
