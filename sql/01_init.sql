-- First-boot warehouse setup for the local Postgres/pgvector container.
-- Runs once from /docker-entrypoint-initdb.d when the named volume is empty.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS marts;
CREATE SCHEMA IF NOT EXISTS ai;

COMMENT ON SCHEMA raw IS
  'Landing zone for source-faithful FloodNet extracts from NYC Open Data (aq7i-eu5q).';
COMMENT ON SCHEMA staging IS
  'Cleaned and typed FloodNet records prepared for dimensional modeling.';
COMMENT ON SCHEMA marts IS
  'Analytics-ready star schema tables for BI, tests, and later RAG/MCP consumers.';
COMMENT ON SCHEMA ai IS
  'Applied AI layer for pgvector embeddings, full-text search, and later MCP consumers.';
