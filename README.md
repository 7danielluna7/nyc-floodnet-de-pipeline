# NYC FloodNet Data Engineering Pipeline

Production-style data engineering pipeline for [NYC Open Data FloodNet street flooding events](https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q) (`aq7i-eu5q`).

FloodNet sensors measure street-level flood depth across New York City. This repository lands those Socrata records in Postgres, models them with dbt, and orchestrates the warehouse locally with Docker. Phase 2 will add a pgvector RAG layer and an MCP interface on the same warehouse.

Docker runs Postgres so the warehouse behaves like a local database on your machine: the Python loader connects to `127.0.0.1:5432` using the same credentials as Compose.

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
| Python loader | Incremental extract into `raw.flood_events` |
| Python unnest job | Expand profile arrays from `raw.flood_events` into `raw.flood_readings` |
| Postgres / pgvector | Local warehouse; vector search reserved for Phase 2 |
| dbt | Staging models, star schema, vulnerability mart, and data tests |
| Airflow / Docker | Local orchestration around the warehouse |
| GitHub Actions | CI for lint, tests, and warehouse checks |

## Repository structure

```text
.
├── airflow/                      # Orchestration DAGs and Airflow config (later)
├── dbt/                          # dbt-postgres project: staging, marts, and tests
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── macros/generate_schema_name.sql
│   ├── models/staging/           # Silver views over raw FloodNet tables
│   ├── models/marts/             # Gold star schema and vulnerability mart
│   └── tests/                    # Singular data-quality SQL tests
├── ingestion/
│   ├── socrata_extract.py        # Incremental Socrata loader into raw.flood_events
│   └── unnest_readings.py        # Unnest profile arrays into raw.flood_readings
├── sql/
│   └── 01_init.sql               # Enables pgvector; creates raw, staging, marts
├── tests/
│   ├── test_socrata_extract.py   # Unit tests for hashing, parsing, and pagination
│   └── test_unnest_readings.py   # Offline tests for profile parsing and unnesting
├── .github/workflows/            # CI workflows (later)
├── docker-compose.yml            # Local Postgres 16 + pgvector
├── requirements.txt              # Python dependencies
├── .env.example                  # Documented local environment template
└── README.md
```

## Local quickstart

Prerequisites: Docker Engine with Compose v2, Python 3.11+.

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

## Tests

Unit tests mock HTTP and do not need a live Socrata connection or Postgres:

```bash
pytest -v
```

Warehouse quality checks run with dbt after the raw tables are loaded:

```bash
set -a && source .env && set +a
dbt test --project-dir dbt --profiles-dir dbt
```

## Dataset

- **Source:** NYC Open Data, Department of Environmental Protection
- **Dataset ID:** `aq7i-eu5q`
- **Grain:** one QC'd flood event per sensor, including start/end times, max depth, duration, and a depth time series
- **API:** `https://data.cityofnewyork.us/resource/aq7i-eu5q.json`

## Roadmap

1. Dockerized Postgres/pgvector, schemas, and repo layout
2. Incremental Python ingestion from Socrata into `raw.flood_events`
3. Unnest `flood_profile_depth_inches` / `flood_profile_time_secs` into `raw.flood_readings`
4. **This change:** dbt staging, star schema, `mart_sensor_vulnerability`, and tests
5. Airflow orchestration and GitHub Actions CI
6. Phase 2: pgvector RAG and MCP over the warehouse
