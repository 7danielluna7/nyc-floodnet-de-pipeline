"""Shared constants for the Phase 2A RAG layer."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AI_RAG_SQL_PATH = REPO_ROOT / "sql" / "02_ai_rag.sql"

DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_EMBEDDING_PROVIDER = "local"
DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 50
DEFAULT_BATCH_SIZE = 64
DEFAULT_VECTOR_WEIGHT = 1.0
DEFAULT_LEXICAL_WEIGHT = 1.0
SNIPPET_CHARS = 280

DOC_TYPE_SENSOR = "sensor_profile"
DOC_TYPE_HOTSPOT = "drainage_hotspot"
DOC_TYPE_BOROUGH = "borough_summary"
DOC_TYPES = (DOC_TYPE_SENSOR, DOC_TYPE_HOTSPOT, DOC_TYPE_BOROUGH)

SOURCE_SENSOR_VULNERABILITY = "marts.mart_sensor_vulnerability"
SOURCE_TEMPORARY_FIX_HOTSPOTS = "marts.mart_temporary_fix_hotspots"
SOURCE_BOROUGH_FLOOD_VS_311 = "marts.mart_borough_flood_vs_311"


def get_embedding_dimension(environ: dict[str, str] | None = None) -> int:
    """Return the configured dense-vector dimension (default 384)."""
    env = environ if environ is not None else os.environ
    raw = env.get("EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION)).strip()
    try:
        dimension = int(raw)
    except ValueError as exc:
        raise ValueError("EMBEDDING_DIMENSION must be a positive integer") from exc
    if dimension <= 0:
        raise ValueError("EMBEDDING_DIMENSION must be a positive integer")
    return dimension
