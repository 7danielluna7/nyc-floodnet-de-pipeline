-- Phase 2A Applied AI layer: pgvector + Postgres full-text knowledge corpus.
-- Safe to re-run. Python bootstrap also applies this file so existing volumes
-- that skipped docker-entrypoint-initdb.d still receive the AI schema.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS ai;

COMMENT ON SCHEMA ai IS
  'Applied AI layer: citation-ready FloodNet / NYC 311 documents with dense embeddings and full-text search.';

CREATE TABLE IF NOT EXISTS ai.knowledge_documents (
    doc_id TEXT PRIMARY KEY,
    doc_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    borough TEXT,
    source_table TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
    ) STORED,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT knowledge_documents_doc_type_chk
        CHECK (doc_type IN ('sensor_profile', 'drainage_hotspot', 'borough_summary'))
);

CREATE INDEX IF NOT EXISTS knowledge_documents_embedding_hnsw_idx
    ON ai.knowledge_documents
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS knowledge_documents_content_tsv_gin_idx
    ON ai.knowledge_documents
    USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS knowledge_documents_doc_type_idx
    ON ai.knowledge_documents (doc_type);

CREATE INDEX IF NOT EXISTS knowledge_documents_borough_idx
    ON ai.knowledge_documents (borough);

COMMENT ON TABLE ai.knowledge_documents IS
  'Idempotent RAG corpus keyed by deterministic doc_id values such as sensor:<sensor_id>.';
