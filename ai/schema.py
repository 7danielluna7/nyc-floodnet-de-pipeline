"""Idempotent bootstrap for the ai.knowledge_documents RAG schema."""

from __future__ import annotations

import re
from typing import Any

from ai.config import AI_RAG_SQL_PATH, DEFAULT_EMBEDDING_DIMENSION, get_embedding_dimension

_VECTOR_DIM_RE = re.compile(r"vector\(\d+\)")


def render_ai_rag_sql(dimension: int | None = None) -> str:
    """Return sql/02_ai_rag.sql with the configured embedding dimension."""
    dim = DEFAULT_EMBEDDING_DIMENSION if dimension is None else dimension
    if dim <= 0:
        raise ValueError("embedding dimension must be a positive integer")
    sql = AI_RAG_SQL_PATH.read_text(encoding="utf-8")
    return _VECTOR_DIM_RE.sub(f"vector({dim})", sql, count=1)


def ensure_ai_schema(conn: Any, dimension: int | None = None) -> int:
    """Create the AI schema, table, and indexes if they do not already exist."""
    dim = get_embedding_dimension() if dimension is None else dimension
    sql = render_ai_rag_sql(dim)
    with conn.cursor() as cur:
        cur.execute(sql)
    return dim
