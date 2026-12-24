"""Build an idempotent FloodNet / NYC 311 RAG corpus in ai.knowledge_documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Iterable, Mapping, Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ai.config import (
    DEFAULT_BATCH_SIZE,
    DOC_TYPE_BOROUGH,
    DOC_TYPE_HOTSPOT,
    DOC_TYPE_SENSOR,
    SOURCE_BOROUGH_FLOOD_VS_311,
    SOURCE_SENSOR_VULNERABILITY,
    SOURCE_TEMPORARY_FIX_HOTSPOTS,
)
from ai.embeddings import Embedder, format_vector_literal, get_embedder
from ai.schema import ensure_ai_schema
from ingestion.socrata_extract import load_database_config

LOGGER = logging.getLogger("ai.build_corpus")

SENSOR_QUERY = """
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
ORDER BY vulnerability_rank, sensor_id
"""

HOTSPOT_QUERY = """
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
ORDER BY temporary_fix_rank, normalized_location_key
"""

BOROUGH_QUERY = """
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
ORDER BY borough
"""

UPSERT_SQL = """
INSERT INTO ai.knowledge_documents (
    doc_id,
    doc_type,
    title,
    content,
    borough,
    source_table,
    metadata,
    embedding,
    updated_at
) VALUES (
    %(doc_id)s,
    %(doc_type)s,
    %(title)s,
    %(content)s,
    %(borough)s,
    %(source_table)s,
    %(metadata)s,
    %(embedding)s::vector,
    NOW()
)
ON CONFLICT (doc_id) DO UPDATE SET
    doc_type = EXCLUDED.doc_type,
    title = EXCLUDED.title,
    content = EXCLUDED.content,
    borough = EXCLUDED.borough,
    source_table = EXCLUDED.source_table,
    metadata = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding,
    updated_at = NOW()
"""

DELETE_STALE_SQL = """
DELETE FROM ai.knowledge_documents
WHERE doc_id <> ALL(%(doc_ids)s)
"""

_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    doc_type: str
    title: str
    content: str
    borough: str | None
    source_table: str
    metadata: dict[str, Any]


def slugify(value: str | None) -> str:
    """Return a lowercase hyphen slug suitable for deterministic document ids."""
    text = (value or "").strip().lower()
    slug = _SLUG_RE.sub("-", text).strip("-")
    return slug or "unknown"


def _short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]


def sensor_doc_id(sensor_id: str) -> str:
    return f"sensor:{sensor_id}"


def hotspot_doc_id(
    borough: str | None,
    sample_address: str | None,
    normalized_location_key: str,
    *,
    used_ids: set[str] | None = None,
) -> str:
    borough_part = (borough or "Unknown").strip() or "Unknown"
    address_slug = slugify(sample_address) if sample_address else slugify(normalized_location_key)
    doc_id = f"hotspot:{borough_part}:{address_slug}"
    if used_ids is not None and doc_id in used_ids:
        doc_id = f"{doc_id}:{_short_hash(normalized_location_key)}"
    return doc_id


def borough_doc_id(borough: str) -> str:
    return f"borough:{borough}"


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    return float(text)


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(number)


def format_number(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    if number is None:
        return "not recorded"
    return f"{number:.{digits}f}"


def format_int(value: Any) -> str:
    number = _as_int(value)
    if number is None:
        return "not recorded"
    return f"{number:,}"


def format_pct(value: Any, digits: int = 1) -> str:
    number = _as_float(value)
    if number is None:
        return "not recorded"
    return f"{number:.{digits}f}%"


def format_rate_pct(value: Any, digits: int = 1) -> str:
    number = _as_float(value)
    if number is None:
        return "not recorded"
    return f"{number * 100:.{digits}f}%"


def format_timestamp(value: Any) -> str:
    if value is None:
        return "not recorded"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    return text[:10] if text else "not recorded"


def _json_ready(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def metadata_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _json_ready(value) for key, value in row.items()}


def format_sensor_document(row: Mapping[str, Any]) -> KnowledgeDocument:
    sensor_id = str(row["sensor_id"])
    sensor_name = str(row.get("sensor_name") or sensor_id)
    borough = str(row.get("borough") or "Unknown")
    title = f"{sensor_name} ({borough}) FloodNet sensor vulnerability profile"
    content = (
        f"FloodNet sensor {sensor_name} (sensor_id {sensor_id}) in {borough} recorded "
        f"{format_int(row.get('event_count'))} flood events. "
        f"Average max depth was {format_number(row.get('avg_max_depth_inches'))} inches and "
        f"p90 max depth was {format_number(row.get('p90_max_depth_inches'))} inches. "
        f"Average drain time was {format_number(row.get('avg_drain_time_mins'))} minutes "
        f"({format_number(row.get('avg_drain_mins_per_inch'))} minutes per inch). "
        f"{format_pct(row.get('pct_events_over_12_in'))} of events exceeded 12 inches. "
        f"p90 peak rise rate was {format_number(row.get('p90_peak_rise_rate_in_per_hr'))} inches per hour. "
        f"Vulnerability score is {format_number(row.get('vulnerability_score'))} "
        f"(rank {format_int(row.get('vulnerability_rank'))}). "
        f"Percentile ranks: recurrence {format_number(row.get('recurrence_percentile'), 3)}, "
        f"drainage {format_number(row.get('drainage_percentile'), 3)}, "
        f"severity {format_number(row.get('severity_percentile'), 3)}, "
        f"rise rate {format_number(row.get('rise_rate_percentile'), 3)}."
    )
    return KnowledgeDocument(
        doc_id=sensor_doc_id(sensor_id),
        doc_type=DOC_TYPE_SENSOR,
        title=title,
        content=content,
        borough=borough,
        source_table=SOURCE_SENSOR_VULNERABILITY,
        metadata=metadata_from_row(row),
    )


def format_hotspot_document(
    row: Mapping[str, Any],
    *,
    used_ids: set[str] | None = None,
) -> KnowledgeDocument:
    location_key = str(row["normalized_location_key"])
    sample_address = str(row.get("sample_address") or location_key)
    borough = str(row.get("borough") or "Unknown")
    zip_code = str(row.get("incident_zip") or "unknown ZIP")
    category = str(row.get("primary_category") or "other_drainage")
    doc_id = hotspot_doc_id(borough, sample_address, location_key, used_ids=used_ids)
    title = f"{sample_address} ({borough}) repeat NYC 311 drainage hotspot"
    content = (
        f"Repeat NYC 311 drainage hotspot at {sample_address}, {borough} {zip_code}. "
        f"Primary category is {category.replace('_', ' ')}. "
        f"The location generated {format_int(row.get('total_tickets'))} DEP Sewer tickets "
        f"from {format_timestamp(row.get('first_ticket_at'))} to {format_timestamp(row.get('last_ticket_at'))}. "
        f"Repeat tickets after close: {format_int(row.get('repeat_within_30d'))} within 30 days, "
        f"{format_int(row.get('repeat_within_90d'))} within 90 days, and "
        f"{format_int(row.get('repeat_within_180d'))} within 180 days. "
        f"The 180-day repeat rate is {format_rate_pct(row.get('repeat_rate_180d'))}. "
        f"Median days between tickets: {format_number(row.get('median_days_between_tickets'))}. "
        f"Average hours to close: {format_number(row.get('avg_hours_to_close'))}. "
        f"Temporary-fix score is {format_number(row.get('temporary_fix_score'))} "
        f"(rank {format_int(row.get('temporary_fix_rank'))})."
    )
    metadata = metadata_from_row(row)
    metadata["normalized_location_key"] = location_key
    return KnowledgeDocument(
        doc_id=doc_id,
        doc_type=DOC_TYPE_HOTSPOT,
        title=title,
        content=content,
        borough=borough,
        source_table=SOURCE_TEMPORARY_FIX_HOTSPOTS,
        metadata=metadata,
    )


def format_borough_document(row: Mapping[str, Any]) -> KnowledgeDocument:
    borough = str(row.get("borough") or "Unknown")
    title = f"{borough} borough flood versus NYC 311 drainage summary"
    content = (
        f"{borough} borough summary: {format_int(row.get('floodnet_sensor_count'))} FloodNet sensors "
        f"recorded {format_int(row.get('total_flood_events'))} flood events. "
        f"Average vulnerability score is {format_number(row.get('avg_vulnerability_score'))} and "
        f"average drain time is {format_number(row.get('avg_drain_mins'))} minutes. "
        f"NYC 311 logged {format_int(row.get('total_311_drainage_tickets'))} DEP drainage tickets, "
        f"including {format_int(row.get('repeat_after_close_180d_count'))} repeat-after-close tickets "
        f"within 180 days, across {format_int(row.get('temporary_fix_hotspot_count'))} "
        f"temporary-fix hotspot locations."
    )
    return KnowledgeDocument(
        doc_id=borough_doc_id(borough),
        doc_type=DOC_TYPE_BOROUGH,
        title=title,
        content=content,
        borough=borough,
        source_table=SOURCE_BOROUGH_FLOOD_VS_311,
        metadata=metadata_from_row(row),
    )


def build_documents(
    sensor_rows: Sequence[Mapping[str, Any]],
    hotspot_rows: Sequence[Mapping[str, Any]],
    borough_rows: Sequence[Mapping[str, Any]],
) -> list[KnowledgeDocument]:
    documents = [format_sensor_document(row) for row in sensor_rows]
    used_ids = {document.doc_id for document in documents}
    for row in hotspot_rows:
        document = format_hotspot_document(row, used_ids=used_ids)
        used_ids.add(document.doc_id)
        documents.append(document)
    documents.extend(format_borough_document(row) for row in borough_rows)
    return documents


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


def fetch_mart_rows(conn: psycopg.Connection[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(SENSOR_QUERY)
        sensors = list(cur.fetchall())
        cur.execute(HOTSPOT_QUERY)
        hotspots = list(cur.fetchall())
        cur.execute(BOROUGH_QUERY)
        boroughs = list(cur.fetchall())
    return sensors, hotspots, boroughs


def _batched(items: Sequence[KnowledgeDocument], batch_size: int) -> Iterable[Sequence[KnowledgeDocument]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def upsert_documents(
    conn: psycopg.Connection[Any],
    documents: Sequence[KnowledgeDocument],
    embedder: Embedder,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    with conn.cursor() as cur:
        for batch in _batched(documents, batch_size):
            texts = [f"{document.title}\n{document.content}" for document in batch]
            vectors = embedder.embed_texts(texts)
            if len(vectors) != len(batch):
                raise RuntimeError("embedder returned a different number of vectors than documents")
            for document, vector in zip(batch, vectors):
                if len(vector) != embedder.dimension:
                    raise RuntimeError(
                        f"embedder returned dimension {len(vector)}; expected {embedder.dimension}"
                    )
                cur.execute(
                    UPSERT_SQL,
                    {
                        "doc_id": document.doc_id,
                        "doc_type": document.doc_type,
                        "title": document.title,
                        "content": document.content,
                        "borough": document.borough,
                        "source_table": document.source_table,
                        "metadata": Jsonb(document.metadata),
                        "embedding": format_vector_literal(vector),
                    },
                )
        doc_ids = [document.doc_id for document in documents]
        if doc_ids:
            cur.execute(DELETE_STALE_SQL, {"doc_ids": doc_ids})
        else:
            cur.execute("DELETE FROM ai.knowledge_documents")
        cur.execute("ANALYZE ai.knowledge_documents")
    conn.commit()


def count_by_doc_type(conn: psycopg.Connection[Any]) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_type, COUNT(*) AS n
            FROM ai.knowledge_documents
            GROUP BY doc_type
            ORDER BY doc_type
            """
        )
        return {str(row["doc_type"]): int(row["n"]) for row in cur.fetchall()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or refresh the FloodNet hybrid RAG corpus in ai.knowledge_documents.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Embedding provider: local (default) or openai.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding and upsert batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer")

    started = time.perf_counter()
    embedder = get_embedder(args.provider)
    with connect() as conn:
        ensure_ai_schema(conn, dimension=embedder.dimension)
        conn.commit()
        sensors, hotspots, boroughs = fetch_mart_rows(conn)
        documents = build_documents(sensors, hotspots, boroughs)
        upsert_documents(conn, documents, embedder, batch_size=args.batch_size)
        counts = count_by_doc_type(conn)

    elapsed = time.perf_counter() - started
    formatted_counts = Counter(document.doc_type for document in documents)
    for doc_type in (DOC_TYPE_SENSOR, DOC_TYPE_HOTSPOT, DOC_TYPE_BOROUGH):
        print(f"doc_type={doc_type} count={formatted_counts.get(doc_type, 0)}")
    print(f"total={sum(formatted_counts.values())}")
    print(f"warehouse_counts={json.dumps(counts, sort_keys=True)}")
    print(f"elapsed_seconds={elapsed:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
