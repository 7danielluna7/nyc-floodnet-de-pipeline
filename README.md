# NYC FloodNet Data Engineering Pipeline

Production-style data engineering pipeline for [NYC Open Data FloodNet street flooding events](https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q) (`aq7i-eu5q`).

FloodNet sensors measure street-level flood depth across New York City. This repository lands those Socrata records in Postgres, models them with dbt, and orchestrates the warehouse locally with Docker. Phase 2 will add a pgvector RAG layer and an MCP interface on the same warehouse.

## Planned architecture

```mermaid
flowchart LR
  A[Socrata API<br/>aq7i-eu5q] --> B[Python incremental loader]
  B --> C[Postgres / pgvector]
  C --> D[dbt star schema and tests]
  D --> E[Airflow / Docker]
  E --> F[GitHub Actions CI]
```

| Layer | Role |
| --- | --- |
| Socrata API | Source of FloodNet flood-event records |
| Python loader | Incremental extract into `raw` |
| Postgres / pgvector | Local warehouse; vector search reserved for Phase 2 |
| dbt | Staging models, star schema, and data tests |
| Airflow / Docker | Local orchestration around the warehouse |
| GitHub Actions | CI for lint, tests, and warehouse checks |

This first change set is the container and warehouse scaffold only. Ingestion scripts and dbt models land in later PRs.

## Repository structure

```text
.
├── airflow/                 # Orchestration DAGs and Airflow config (later)
├── dbt/                     # dbt project, models, and tests (later)
├── ingestion/               # Python Socrata incremental loader (later)
├── sql/
│   └── 01_init.sql          # Enables pgvector; creates raw, staging, marts
├── tests/                   # Pipeline and warehouse tests (later)
├── .github/workflows/       # CI workflows (later)
├── docker-compose.yml       # Local Postgres 16 + pgvector
├── .env.example             # Documented local environment template
└── README.md
```

## Local quickstart

Prerequisites: Docker Engine with Compose v2.

```bash
cp .env.example .env
docker compose up -d
```

Wait until Postgres is healthy, then confirm the schemas:

```bash
docker compose ps
docker compose exec postgres psql -U floodnet -d floodnet -c '\dn'
docker compose exec postgres psql -U floodnet -d floodnet -c '\dx'
```

Defaults bind Postgres to `127.0.0.1:5432` with database `floodnet`. Change credentials in `.env` before sharing a machine. Stop the stack with `docker compose down`. Data persists in the named volume `nyc_floodnet_postgres_data` until you run `docker compose down -v`.

## Dataset

- **Source:** NYC Open Data, Department of Environmental Protection
- **Dataset ID:** `aq7i-eu5q`
- **Grain:** one QC'd flood event per sensor, including start/end times, max depth, duration, and a depth time series
- **API:** `https://data.cityofnewyork.us/resource/aq7i-eu5q.json`

## Roadmap

1. **PR #1 (this scaffold):** Dockerized Postgres/pgvector, schemas, and repo layout
2. Incremental Python ingestion from Socrata into `raw`
3. dbt staging, star schema, and tests
4. Airflow orchestration and GitHub Actions CI
5. Phase 2: pgvector RAG and MCP over the warehouse
