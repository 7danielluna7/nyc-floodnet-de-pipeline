# NYC FloodNet Data Engineering Pipeline

[![CI](https://github.com/7danielluna7/nyc-floodnet-de-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/7danielluna7/nyc-floodnet-de-pipeline/actions/workflows/ci.yml)

Production-style data engineering pipeline for [NYC Open Data FloodNet street flooding events](https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q) (`aq7i-eu5q`).

FloodNet sensors measure street-level flood depth across New York City. This repository lands those Socrata records in Postgres, unnests minute-level profiles, models a star schema with dbt, and orchestrates the warehouse with Airflow. It also extracts NYC 311 DEP drainage / catch-basin tickets and flags repeat "temporary fix / band-aid" locations. GitHub Actions runs unit tests and a warehouse integration job on every push and pull request to `main`. Phase 2A adds a pgvector + Postgres full-text hybrid RAG layer on the same warehouse. Phase 2B exposes that warehouse through a read-only MCP tool server.

Docker runs Postgres so the warehouse behaves like a local database on your machine: the Python loader connects to `127.0.0.1:5432` using the same credentials as Compose.

## Architecture

```mermaid
flowchart LR
  A[Socrata API<br/>aq7i-eu5q] --> B[Python Extract<br/>socrata_extract]
  B --> C[(raw.flood_events)]
  C --> D[Python Unnest<br/>unnest_readings]
  D --> E[(raw.flood_readings)]
  J[Socrata API<br/>erm2-nwe9] --> K[Python Extract<br/>nyc311_extract]
  K --> L[(raw.nyc311_drainage_requests)]
  C --> F[dbt Staging / Marts]
  E --> F
  L --> F
  F --> G[(mart_sensor_vulnerability)]
  F --> M[(mart_temporary_fix_hotspots)]
  F --> N[(mart_borough_flood_vs_311)]
  G --> O[ai.build_corpus]
  M --> O
  N --> O
  O --> P[(ai.knowledge_documents)]
  P --> Q[ai.hybrid_search<br/>vector + lexical RRF]
  H[Airflow<br/>nyc_floodnet_daily_pipeline] --> B
  H --> D
  H --> K
  H --> F
  I[GitHub Actions CI] --> B
  I --> D
  I --> K
  I --> F
```

| Layer | Role |
| --- | --- |
| Socrata API | Source of FloodNet flood-event records and NYC 311 DEP Sewer tickets |
| Python extract | Incremental load into `raw.flood_events` and `raw.nyc311_drainage_requests` |
| Python unnest | Expand profile arrays into `raw.flood_readings` |
| Postgres / pgvector | Local warehouse plus `ai.knowledge_documents` hybrid RAG corpus |
| dbt | Staging models, star schema, vulnerability mart, temporary-fix detector, and data tests |
| Airflow | Daily DAG with FloodNet extract/unnest in parallel with NYC 311 extract, then `dbt_build_and_test` |
| GitHub Actions | Unit tests plus warehouse integration with incremental dbt rebuilds |

## Repository structure

```text
.
├── dbt/                          # dbt-postgres project: staging, marts, and tests
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── macros/generate_schema_name.sql
│   ├── models/staging/           # Silver views over raw FloodNet and NYC 311 tables
│   ├── models/marts/             # Gold star schema, vulnerability, and temporary-fix marts
│   └── tests/                    # Singular data-quality SQL tests
├── ingestion/
│   ├── socrata_extract.py        # Incremental Socrata loader into raw.flood_events
│   ├── unnest_readings.py        # Unnest profile arrays into raw.flood_readings
│   └── nyc311_extract.py         # Incremental NYC 311 DEP Sewer loader
├── ai/
│   ├── embeddings.py             # Local hash embedder and OpenAI-compatible provider
│   ├── build_corpus.py           # Idempotent mart-to-document corpus builder
│   └── hybrid_search.py          # Vector, lexical, and RRF hybrid search
├── mcp_server/
│   ├── db.py                     # Read-only connections, validation, parameterized SQL
│   ├── server.py                 # FastMCP stdio tools and warehouse summary resource
│   └── README.md                 # Cursor / Claude Desktop mcp.json setup
├── evals/
│   ├── golden_queries.json       # Retrieval and MCP groundedness eval cases
│   ├── metrics.py                # Recall@k, Hit@k, MRR@k, and latency percentiles
│   └── run_evals.py              # Head-to-head retrieval + CI quality gates
├── orchestration/
│   ├── Dockerfile                # apache/airflow:2.10.4-python3.12 + pipeline deps
│   ├── entrypoint.sh             # Local Airflow standalone bootstrap
│   └── dags/floodnet_pipeline_dag.py
├── scripts/                      # CI warehouse init, fixture fallback, and key checks
├── sql/
│   ├── 01_init.sql               # Enables pgvector; creates raw, staging, marts, ai
│   └── 02_ai_rag.sql             # knowledge_documents table, HNSW, and GIN indexes
├── tests/
│   ├── test_socrata_extract.py
│   ├── test_unnest_readings.py
│   ├── test_nyc311_extract.py    # Offline NYC 311 transform, watermark, and pagination checks
│   ├── test_ai_rag.py            # Embeddings, RRF, corpus ids, and hybrid search SQL
│   ├── test_mcp_server.py        # MCP tool registration, validation, and read-only SQL
│   ├── test_evals.py             # IR metrics, quality gates, citations, and monotonicity
│   └── test_airflow_dag.py       # Offline DAG parse, schedule, and task-order checks
├── .github/workflows/ci.yml      # unit-tests and warehouse-integration jobs
├── docker-compose.yml            # Postgres by default; Airflow via orchestration profile
├── requirements.txt              # Python dependencies (Airflow stays in Docker)
├── .env.example                  # Documented local environment template
└── README.md
```

## Local quickstart

Prerequisites: Docker Engine with Compose v2, Python 3.11+.

```bash
cp .env.example .env
docker compose up -d
```

`docker compose up -d` starts only Postgres. Wait until it is healthy, then confirm the schemas:

```bash
docker compose ps
docker compose exec postgres psql -U floodnet -d floodnet -c '\dn'
docker compose exec postgres psql -U floodnet -d floodnet -c '\dx'
```

Defaults bind Postgres to `127.0.0.1:5432` with database `floodnet`. Change credentials in `.env` before sharing a machine. Stop the stack with `docker compose down`. Data persists in the named volume `nyc_floodnet_postgres_data` until you run `docker compose down -v`.

## Python setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Incremental ingestion

The loader reads `POSTGRES_*` and optional `SOCRATA_APP_TOKEN` from the environment or `.env`. It creates `raw.flood_events` if needed, then upserts events keyed by `event_id = sha256(sensor_id|flood_start_time)`.

On a normal run it uses `SELECT MAX(flood_start_time) FROM raw.flood_events` as an exclusive watermark and requests `$where=flood_start_time > '...'`. Depth and time profile arrays are stored as raw text on `raw.flood_events` so a later job can unnest them without calling Socrata again.

```bash
# Incremental load into the Docker warehouse
python -m ingestion.socrata_extract

# Ignore the table watermark and reload from the beginning
python -m ingestion.socrata_extract --full-refresh

# Start after an explicit timestamp
python -m ingestion.socrata_extract --since 2026-01-01T00:00:00

# Small smoke test
python -m ingestion.socrata_extract --limit 5 --max-rows 5
```

Confirm landed rows:

```bash
docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT COUNT(*) AS events, MAX(flood_start_time) AS watermark FROM raw.flood_events;'
```

## Unnest flood readings

`python -m ingestion.unnest_readings` reads `raw.flood_events` in Postgres and expands the stored profile arrays into `raw.flood_readings`. It does not call Socrata. Each reading is keyed by the composite primary key `(event_id, reading_offset_secs)`, so re-runs upsert the same rows and stay idempotent.

By default the job is incremental: it selects events that do not yet have readings, ordered by `flood_start_time ASC, event_id ASC`. Loads use `COPY` into a temp table and `ON CONFLICT` upserts in batches.

```bash
# Smoke test: unnest a few events already landed in raw.flood_events
python -m ingestion.unnest_readings --limit 10

# Incremental: only events that do not yet have rows in raw.flood_readings
python -m ingestion.unnest_readings

# Re-process every event and upsert readings again
python -m ingestion.unnest_readings --full-refresh
```

Confirm unnested rows:

```bash
docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT COUNT(*) AS readings, COUNT(DISTINCT event_id) AS events FROM raw.flood_readings;'
```

## NYC 311 drainage extractor

`python -m ingestion.nyc311_extract` loads NYC 311 service requests from [`erm2-nwe9`](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9) into `raw.nyc311_drainage_requests`. The extractor reuses the same `POSTGRES_*` / optional `SOCRATA_APP_TOKEN` pattern as the FloodNet loader, retries transient HTTP failures, and upserts on `unique_key`.

Server-side `$where` keeps only `agency='DEP'` and `complaint_type='Sewer'`, which covers catch-basin clogging, sewer backups, street flooding, and related drainage descriptors. Pages are ordered by `created_date ASC, unique_key ASC`.

On a normal run the exclusive watermark is `SELECT MAX(created_date) FROM raw.nyc311_drainage_requests`. If the table is empty and `--since` is omitted, the loader starts at the inclusive historical floor `2020-10-01T00:00:00.000`. Full historical pages use keyset pagination on `(created_date, unique_key)`. GitHub Actions CI keeps its bounded smoke load (`--max-rows` via `scripts/ci_load_nyc311.py`).

```bash
# Incremental load into the Docker warehouse
python -m ingestion.nyc311_extract

# Ignore the table watermark and the default lookback
python -m ingestion.nyc311_extract --full-refresh

# Start after an explicit timestamp
python -m ingestion.nyc311_extract --since 2024-01-01 --limit 1000 --max-rows 3000

# Small smoke test
python -m ingestion.nyc311_extract --limit 5 --max-rows 5
```

Confirm landed rows:

```bash
docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT COUNT(*) AS tickets, MAX(created_date) AS watermark FROM raw.nyc311_drainage_requests;'
```

## dbt star schema and vulnerability mart

The `dbt/` project reads `POSTGRES_*` from the environment (copy `.env.example` to `.env` and export those variables). Staging models land in schema `staging` as views. Marts land in schema `marts` as tables, with incremental `delete+insert` loads on the fact models. No external dbt packages are required.

Star schema:

- `staging.stg_flood_events` / `staging.stg_flood_readings`: cleaned Silver views with borough, calendar keys, drainage ratios, and minute-level rise rates
- `marts.dim_sensor`: one row per sensor
- `marts.dim_date`: calendar covering observed flood dates
- `marts.fct_flood_events`: one row per flood event
- `marts.fct_flood_readings`: one row per minute-level reading
- `marts.mart_sensor_vulnerability`: one row per sensor ranking drainage bottlenecks with an explainable 0–100 `vulnerability_score`

`mart_sensor_vulnerability` combines percentile ranks for how often a sensor floods, how slowly water drains, how deep the water gets, and how quickly depth rises. Rank 1 is the most vulnerable sensor.

Temporary-fix detector:

- `staging.stg_nyc311_drainage`: Silver view that normalizes borough names to match `dim_sensor`, builds `normalized_location_key`, classifies `drainage_category`, and flags tickets filed 30 / 90 / 180 days after the previous ticket at the same location closed
- `marts.mart_temporary_fix_hotspots`: one row per repeat location (`total_tickets >= 2`) with an explainable 0–100 `temporary_fix_score` from 180-day repeat count, 180-day repeat rate, and ticket frequency
- `marts.mart_borough_flood_vs_311`: one row per borough comparing FloodNet sensor vulnerability aggregates with 311 drainage volume and temporary-fix hotspot counts

A high `temporary_fix_score` means the same address keeps generating new DEP drainage tickets shortly after the prior ticket closed, which is the band-aid / temporary-fix pattern. Rank 1 is the strongest repeat-cleaning signal.

```bash
# Load POSTGRES_* from .env so dbt can reach the Docker warehouse
set -a && source .env && set +a

dbt build --project-dir dbt --profiles-dir dbt
dbt test --project-dir dbt --profiles-dir dbt
```

Inspect the highest-risk sensors:

```bash
docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT sensor_id, borough, event_count, vulnerability_score, vulnerability_rank
   FROM marts.mart_sensor_vulnerability
   ORDER BY vulnerability_rank
   LIMIT 5;'
```

Inspect temporary-fix hotspots and the borough comparison:

```bash
docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT temporary_fix_rank, sample_address, borough, total_tickets,
          repeat_within_180d, temporary_fix_score
   FROM marts.mart_temporary_fix_hotspots
   ORDER BY temporary_fix_rank
   LIMIT 5;'

docker compose exec postgres psql -U floodnet -d floodnet -c \
  'SELECT borough, floodnet_sensor_count, total_flood_events,
          avg_vulnerability_score, total_311_drainage_tickets,
          temporary_fix_hotspot_count
   FROM marts.mart_borough_flood_vs_311
   ORDER BY borough;'
```

## Full-dataset benchmarks

Verified locally on 2026-12-24 against Docker `pgvector/pgvector:pg16` after a clean volume and a real NYC Open Data pull of `aq7i-eu5q`. Counts and wall-clock times below are measured from that run.

| Step | Command | Result | Wall-clock |
| --- | --- | --- | --- |
| Extract | `python -m ingestion.socrata_extract --full-refresh` | 3,829 events from 325 sensors | 6.351 s |
| Unnest | `python -m ingestion.unnest_readings` | 495,162 readings across 3,829 events | 9.051 s |
| Transform + test | `dbt build --project-dir dbt --profiles-dir dbt` | PASS=65 WARN=0 ERROR=0 | 8.661 s |

Warehouse row counts after that run:

| Relation | Rows |
| --- | --- |
| `raw.flood_events` | 3,829 |
| `raw.flood_readings` | 495,162 |
| `marts.fct_flood_events` | 3,829 |
| `marts.fct_flood_readings` | 495,162 |
| `marts.dim_sensor` | 325 |
| `marts.mart_sensor_vulnerability` | 325 |

Full-dataset Top 5 rows from `marts.mart_sensor_vulnerability`:

| Rank | Sensor | Borough | Events | Score |
| --- | --- | --- | --- | --- |
| 1 | `Q-woodhull-ave-193rd-st-2msf80` (Q - Woodhull Ave/ 193rd St) | Queens | 8 | 88.50 |
| 2 | `Q-moncriff-dr-104th-st-2z1iuo` (Q - 164th Dr/104th St) | Queens | 13 | 86.88 |
| 3 | `Q-204th-st-100th-ave-2msf80` (Q - 204th St/ 100th Ave) | Queens | 4 | 86.57 |
| 4 | `SI-bay-st-minthorne-st-2agb10` (SI - Minthorne St/ Victory Blvd) | Staten Island | 16 | 86.42 |
| 5 | `Q-56th-ave-springfield-blvd-1zbc0d` (Q - 56th Ave/ Springfield Blvd) | Queens | 6 | 84.10 |

### NYC 311 DEP Sewer "Temporary Fix" Detector (40-day verified pull)

Verified locally on 2026-12-24 against Docker `pgvector/pgvector:pg16` from [PR #6](https://github.com/7danielluna7/nyc-floodnet-de-pipeline/pull/6). This 40-day NYC 311 DEP Sewer pull is independent of the FloodNet full-dataset tables above.

- Command: `python -m ingestion.nyc311_extract --since 2024-01-01 --limit 1000 --max-rows 3000`
- Result: `3,000` DEP Sewer tickets (`2024-01-01` to `2024-02-09`) loaded in `7.460 s`; `pytest -v` `76/76` passed (`0.24 s`); `dbt build` `PASS=98 WARN=0 ERROR=0` across two consecutive idempotent runs.

Real Top 5 rows from `marts.mart_temporary_fix_hotspots`:

| Rank | Address | Borough | ZIP | Category | Tickets | Repeat <= 30d | 180d Repeat Rate | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `1043 ELDER AVENUE` | Bronx | 10472 | `sewer_backup` | 12 | 10 | 90.9% | 77.16 |
| 2 | `196 LEE AVENUE` | Brooklyn | 11211 | `catch_basin` | 7 | 6 | 100.0% | 76.95 |
| 3 | `117-31 199 STREET` | Queens | 11412 | `sewer_backup` | 6 | 4 | 80.0% | 75.97 |
| 4 | `2265 WESTCHESTER AVENUE` | Bronx | 10462 | `sewer_backup` | 6 | 4 | 80.0% | 75.97 |
| 5 | `168-34 JAMAICA AVENUE` | Queens | 11432 | `sewer_backup` | 5 | 4 | 100.0% | 75.76 |

## Phase 2A hybrid RAG

After `dbt build`, `python -m ai.build_corpus` reads `marts.mart_sensor_vulnerability`, `marts.mart_temporary_fix_hotspots`, and `marts.mart_borough_flood_vs_311` and upserts citation-ready documents into `ai.knowledge_documents`. Document ids are deterministic (`sensor:<sensor_id>`, `hotspot:<borough>:<address_slug>`, `borough:<borough>`), so re-runs stay idempotent.

The default embedder is `LocalHashEmbedder` (384-d signed feature hashing, no API key). Set `EMBEDDING_PROVIDER=openai` plus `EMBEDDING_API_KEY` / `OPENAI_API_KEY`, `EMBEDDING_BASE_URL`, and `EMBEDDING_MODEL` to swap in an OpenAI-compatible embedding endpoint without changing retrieval code.

`python -m ai.hybrid_search` supports `--mode vector`, `--mode lexical`, and the default `--mode hybrid`, which fuses the two ranked lists with Reciprocal Rank Fusion (`1/(k + rank)`, default `k=60`). Optional `--borough` and `--doc-type` filters are bound as SQL parameters.

```bash
python -m ai.build_corpus
python -m ai.hybrid_search --query "Which Queens sensors flood most during high tides?" --top-k 5 --mode hybrid
python -m ai.hybrid_search --query "Bronx repeat 311 catch basin hotspots" --borough Bronx --doc-type drainage_hotspot --json
```

## Phase 2B read-only MCP server

`python -m mcp_server.server` starts a stdio MCP server with five typed tools and one resource. Connections set `default_transaction_read_only=on` and `statement_timeout=10s`. SQL is parameterized; there is no arbitrary query tool.

- `search_flood_knowledge` wraps `ai.hybrid_search`
- `get_sensor_vulnerability` reads `marts.mart_sensor_vulnerability`
- `get_drainage_hotspots` reads `marts.mart_temporary_fix_hotspots`
- `get_borough_summary` reads `marts.mart_borough_flood_vs_311`
- `predict_storm_flood_risk` scores the latest `marts.mart_ml_flood_features` state with the calibrated HistGradientBoosting pipeline
- resource `floodnet://warehouse/summary` returns table counts and latest dates

Cursor and Claude Desktop setup, including a ready-to-paste `mcp.json` snippet, lives in [`mcp_server/README.md`](mcp_server/README.md).

## Phase 2C automated CI eval harness

`python -m evals.run_evals` scores hybrid RAG retrieval and MCP tool groundedness against `evals/golden_queries.json`. Relevance is computed from warehouse metadata (`doc_type`, `borough`, `doc_id`, keywords), so the suite needs no LLM or API key.

Retrieval cases run head-to-head in `vector`, `lexical`, and `hybrid` mode and report Recall@5, Hit@1, MRR@5, and latency percentiles. MCP checks cover all five tools plus `floodnet://warehouse/summary`, citation integrity against `ai.knowledge_documents`, the read-only write guardrail, calibrated probability bounds, and storm-vs-dry monotonicity.

```bash
python -m evals.run_evals --profile full --output eval_report.json
python -m evals.run_evals --profile ci --min-hybrid-recall 0.50 --min-hybrid-mrr 0.50 --min-groundedness 1.0
```

`--profile ci` keeps the GitHub Actions fixture from flaking when fewer sensor or 311 rows are loaded. The runner exits `1` if any quality gate fails.

## Airflow orchestration

Apache Airflow is isolated to Docker. It is not installed by `requirements.txt`.

```bash
cp .env.example .env
docker compose --profile orchestration up -d
```

This starts Postgres and Airflow standalone. Open [http://localhost:8080](http://localhost:8080) and sign in with `admin` / `admin` (override `AIRFLOW_WWW_USER_USERNAME` and `AIRFLOW_WWW_USER_PASSWORD` in `.env`).

The DAG `nyc_floodnet_daily_pipeline` runs `@daily` with `catchup=False`, `max_active_runs=1`, and two retries five minutes apart:

```text
extract_socrata_events >> unnest_flood_readings >> dbt_build_and_test
extract_nyc311_drainage >> dbt_build_and_test
```

`extract_nyc311_drainage` runs `python -m ingestion.nyc311_extract --max-rows 5000` in parallel with the FloodNet extract/unnest branch.

Inside the Compose network the warehouse host is `postgres`. Trigger a run from the UI, or:

```bash
docker compose --profile orchestration exec airflow \
  airflow dags trigger nyc_floodnet_daily_pipeline
```

Stop Airflow without deleting warehouse data:

```bash
docker compose --profile orchestration down
```

## GitHub Actions CI

`.github/workflows/ci.yml` runs on `push` to `main` and on `pull_request` targeting `main`.

1. **unit-tests**: Python 3.12, `pip install -r requirements.txt`, `pytest -v`
2. **warehouse-integration**: `pgvector/pgvector:pg16` service on port 5432, schema init, a bounded Socrata smoke load with a deterministic offline fixture fallback, `unnest_readings`, a bounded NYC 311 smoke load with repeat-after-close fixtures, `dbt build` twice, duplicate-key assertions, `ai.build_corpus`, a smoke `ai.hybrid_search` query, a live smoke of the read-only MCP tools, and `python -m evals.run_evals --profile ci` quality gates

The offline fallback keeps CI green if Socrata is temporarily unavailable. The 311 fixtures include repeat-after-close tickets so `mart_temporary_fix_hotspots` stays non-empty even offline.

## Tests

Unit tests mock HTTP and do not need a live Socrata connection, Postgres, or Apache Airflow:

```bash
pytest -v
```

Warehouse quality checks run with dbt after the raw tables are loaded:

```bash
set -a && source .env && set +a
dbt test --project-dir dbt --profiles-dir dbt
```

## Dataset

- **FloodNet source:** NYC Open Data, Department of Environmental Protection
- **FloodNet dataset ID:** `aq7i-eu5q`
- **FloodNet grain:** one QC'd flood event per sensor, including start/end times, max depth, duration, and a depth time series
- **FloodNet API:** `https://data.cityofnewyork.us/resource/aq7i-eu5q.json`
- **NYC 311 source:** NYC Open Data 311 Service Requests
- **NYC 311 dataset ID:** `erm2-nwe9`
- **NYC 311 grain:** one service request, filtered to `agency='DEP'` and `complaint_type='Sewer'`
- **NYC 311 API:** `https://data.cityofnewyork.us/resource/erm2-nwe9.json`

## Roadmap

- [x] Dockerized Postgres/pgvector, schemas, and repo layout
- [x] Incremental Python ingestion from Socrata into `raw.flood_events`
- [x] Unnest `flood_profile_depth_inches` / `flood_profile_time_secs` into `raw.flood_readings`
- [x] dbt staging, star schema, `mart_sensor_vulnerability`, and tests
- [x] Airflow orchestration, GitHub Actions CI, and full-dataset benchmarks
- [x] NYC 311 DEP drainage extractor, temporary-fix detector marts, and Airflow/CI integration
- [x] Phase 2A: pgvector + Postgres full-text hybrid RAG with Reciprocal Rank Fusion
- [x] Phase 2B: read-only MCP tool server over the warehouse, RAG corpus, and flood-risk model
- [x] Phase 2C: automated CI eval harness for hybrid retrieval and MCP groundedness
