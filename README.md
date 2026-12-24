# NYC FloodNet Data Engineering Pipeline

Production-style data engineering pipeline for [NYC Open Data FloodNet street flooding events](https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q) (`aq7i-eu5q`).

FloodNet sensors measure street-level flood depth across New York City. This repository lands those Socrata records in Postgres, unnests minute-level profiles, models a star schema with dbt, and orchestrates the warehouse with Airflow. GitHub Actions runs unit tests and a warehouse integration job on every push and pull request to `main`. Phase 2 will add a pgvector RAG layer and an MCP interface on the same warehouse.

Docker runs Postgres so the warehouse behaves like a local database on your machine: the Python loader connects to `127.0.0.1:5432` using the same credentials as Compose.

## Architecture

```mermaid
flowchart LR
  A[Socrata API<br/>aq7i-eu5q] --> B[Python Extract<br/>socrata_extract]
  B --> C[(raw.flood_events)]
  C --> D[Python Unnest<br/>unnest_readings]
  D --> E[(raw.flood_readings)]
  C --> F[dbt Staging / Marts]
  E --> F
  F --> G[(mart_sensor_vulnerability)]
  H[Airflow<br/>nyc_floodnet_daily_pipeline] --> B
  H --> D
  H --> F
  I[GitHub Actions CI] --> B
  I --> D
  I --> F
```

| Layer | Role |
| --- | --- |
| Socrata API | Source of FloodNet flood-event records |
| Python extract | Incremental load into `raw.flood_events` |
| Python unnest | Expand profile arrays into `raw.flood_readings` |
| Postgres / pgvector | Local warehouse; vector search reserved for Phase 2 |
| dbt | Staging models, star schema, vulnerability mart, and data tests |
| Airflow | Daily DAG `extract_socrata_events >> unnest_flood_readings >> dbt_build_and_test` |
| GitHub Actions | Unit tests plus warehouse integration with incremental dbt rebuilds |

## Repository structure

```text
.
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
├── orchestration/
│   ├── Dockerfile                # apache/airflow:2.10.4-python3.12 + pipeline deps
│   ├── entrypoint.sh             # Local Airflow standalone bootstrap
│   └── dags/floodnet_pipeline_dag.py
├── scripts/                      # CI warehouse init, fixture fallback, and key checks
├── sql/
│   └── 01_init.sql               # Enables pgvector; creates raw, staging, marts
├── tests/
│   ├── test_socrata_extract.py
│   ├── test_unnest_readings.py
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
```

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
2. **warehouse-integration**: `pgvector/pgvector:pg16` service on port 5432, schema init, a bounded Socrata smoke load with a deterministic offline fixture fallback, `unnest_readings`, `dbt build` twice, and duplicate-key assertions

The offline fallback keeps CI green if Socrata is temporarily unavailable.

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

- **Source:** NYC Open Data, Department of Environmental Protection
- **Dataset ID:** `aq7i-eu5q`
- **Grain:** one QC'd flood event per sensor, including start/end times, max depth, duration, and a depth time series
- **API:** `https://data.cityofnewyork.us/resource/aq7i-eu5q.json`

## Roadmap

1. Dockerized Postgres/pgvector, schemas, and repo layout
2. Incremental Python ingestion from Socrata into `raw.flood_events`
3. Unnest `flood_profile_depth_inches` / `flood_profile_time_secs` into `raw.flood_readings`
4. dbt staging, star schema, `mart_sensor_vulnerability`, and tests
5. **This change:** Airflow orchestration, GitHub Actions CI, and full-dataset benchmarks
6. Phase 2: pgvector RAG and MCP over the warehouse
