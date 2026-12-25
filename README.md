# NYC FloodNet Data Engineering Pipeline

[![CI](https://github.com/7danielluna7/nyc-floodnet-de-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/7danielluna7/nyc-floodnet-de-pipeline/actions/workflows/ci.yml)

End-to-end data engineering and applied AI pipeline for NYC street flooding. Four live APIs land in a Docker `pgvector/pgvector:pg16` warehouse, `dbt-postgres` builds a star schema and marts, a calibrated flood-risk model scores the 2026 holdout, and a hybrid RAG + read-only MCP layer serves citation-ready answers. GitHub Actions runs **`154/154` `pytest`** plus warehouse integration on every push and pull request to `main`.

FloodNet sensors measure street-level flood depth across New York City. This repository unnests minute-level profiles, joins NYC 311 DEP Sewer tickets with Open-Meteo weather and NOAA Battery tides, and keeps every published metric tied to a verified local warehouse run.

Docker runs Postgres so the warehouse behaves like a local database: the Python loaders connect to `127.0.0.1:5432` using the same credentials as Compose.

## Architecture

```mermaid
flowchart TB
  subgraph apis["4 live APIs"]
    A1["NYC FloodNet<br/>aq7i-eu5q + kb2e-tjy3"]
    A2["NYC 311 DEP Sewer<br/>erm2-nwe9"]
    A3["Open-Meteo Archive<br/>daily NYC weather"]
    A4["NOAA CO-OPS Battery<br/>tides 8518750"]
  end

  subgraph warehouse["Docker pgvector/pg16"]
    RAW["raw landing tables"]
    DBT["dbt-postgres star schema and marts<br/>145/145 dbt build"]
    ML["Calibrated ML and A/B ablation<br/>mart_ml_flood_features"]
    RAG["pgvector + FTS Hybrid RAG<br/>27,390 docs"]
  end

  AF["Airflow DAG<br/>nyc_floodnet_daily_pipeline"]
  MCP["Read-Only FastMCP Tool Server<br/>5 tools"]
  EVAL["Automated CI Eval Harness<br/>154/154 pytest"]
  GHA["GitHub Actions"]

  A1 --> RAW
  A2 --> RAW
  A3 --> RAW
  A4 --> RAW
  RAW --> DBT
  DBT --> ML
  DBT --> RAG
  ML --> MCP
  RAG --> MCP
  MCP --> EVAL
  AF --> RAW
  AF --> DBT
  GHA --> EVAL
  GHA --> DBT
```

| Layer | Role |
| --- | --- |
| Live APIs | FloodNet events and sensor metadata, NYC 311 DEP Sewer tickets, Open-Meteo daily weather, NOAA Battery high/low tides |
| Python extract | Incremental loaders in `ingestion/` write `raw.*` tables with watermarks and idempotent upserts |
| Postgres / pgvector | Docker `pgvector/pgvector:pg16` warehouse with `raw`, `staging`, `marts`, and `ai` schemas |
| dbt-postgres | Staging views, star schema, vulnerability / temporary-fix / borough marts, leak-free ML features; **`145/145` `dbt build`** |
| Airflow | Daily DAG `nyc_floodnet_daily_pipeline` runs FloodNet, 311, and weather/tides extracts, then `dbt build` |
| Calibrated ML | Chronological 2026 holdout, isotonic-calibrated `HistGradientBoosting`, `--predict` storm scenarios, 500m 311 A/B ablation |
| Hybrid RAG | `ai.knowledge_documents` with 384-d HNSW cosine + Postgres `tsvector` GIN + Reciprocal Rank Fusion; **`27,390` docs** |
| FastMCP | Read-only stdio tool server with 5 typed tools and `floodnet://warehouse/summary` |
| GitHub Actions | **`154/154` `pytest`**, warehouse integration, hybrid search smoke, MCP smoke, and `evals.run_evals --profile ci` |

## Data scale and live APIs

Verified against Docker `pgvector/pgvector:pg16` after live pulls.

| Source | Dataset / station | Verified scale |
| --- | --- | --- |
| NYC FloodNet events | [`aq7i-eu5q`](https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q) | **`3,829` flood events**, **`495,162` unnested readings**, **`325` active sensors** |
| NYC FloodNet sensor metadata | [`kb2e-tjy3`](https://data.cityofnewyork.us/Environment/FloodNet-Sensor-Metadata/kb2e-tjy3) | **`496` metadata rows** with install dates |
| NYC 311 DEP Sewer | [`erm2-nwe9`](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9) | **`169,853` historical tickets** (`2020-10-01` → `2026-07-29`) |
| Open-Meteo Archive weather | [archive-api.open-meteo.com](https://archive-api.open-meteo.com/v1/archive) | **`2,221` daily rows** (`2020-11-01` → `2026-11-30`) |
| NOAA CO-OPS Battery tides | station [`8518750`](https://tidesandcurrents.noaa.gov/stationhome.html?id=8518750) | **`2,221` daily rows** (`2020-11-01` → `2026-11-30`) |

Warehouse row counts after the full-dataset run:

| Relation | Rows |
| --- | ---: |
| `raw.flood_events` | 3,829 |
| `raw.flood_readings` | 495,162 |
| `raw.nyc311_drainage_requests` | 169,853 |
| `raw.nyc_daily_weather` | 2,221 |
| `raw.nyc_daily_tides` | 2,221 |
| `raw.floodnet_sensor_metadata` | 496 |
| `marts.dim_sensor` | 325 |
| `marts.mart_sensor_vulnerability` | 325 |
| `marts.mart_ml_flood_features` | 243,882 |
| `ai.knowledge_documents` | 27,390 |

## Phase 1 — Data engineering and calibrated ML

### Warehouse quality

| Check | Result |
| --- | --- |
| `dbt build --project-dir dbt --profiles-dir dbt` | **`145/145`** (`WARN=0`, `ERROR=0`) |
| `pytest -v` | **`154/154`** |

### Exposure-bias fix

`marts.mart_ml_flood_features` keeps only post-install sensor-days (`obs_date >= LEAST(date_deployed, first_flood_date)`). That filter removed **`473,068` pre-deployment zero rows** (`716,950` → **`243,882` real sensor-days**). Historical sensor features use prior days only.

### Strict chronological 2026 holdout

Holdout: `obs_date >= 2026-01-01` → **`99,273` rows / `1,543` floods**.

Calibrated `HistGradientBoosting` on the leak-free feature set:

| Metric | Value |
| --- | --- |
| PR-AUC | **`0.2787`** (`2.4x` static baseline `0.1157`) |
| ROC-AUC | **`0.8783`** |
| Brier score | **`0.0127`** (mean predicted `1.30%` vs `1.55%` observed) |
| High-rain daily Recall@20 | **`45.3%`** |

High-rain days use `precipitation_sum_mm >= 10`. The static baseline ranks sensors by `prior_flood_count`.

### 500m rolling NYC 311 A/B ablation

Nearby DEP Sewer tickets within 500 meters are rolled with `ROWS BETWEEN N PRECEDING AND 1 PRECEDING`, so the observation date itself stays out of the features.

| Holdout | Top-20 precision | Overall PR-AUC |
| --- | --- | --- |
| Full 2026 | `70%` → **`80%`** | `0.2787` vs `0.2755` |
| 311-covered 2026 (`2026-01-01` → `2026-07-29`) | `70%` → **`75%`** | honest null lift on overall PR-AUC |

The 311 features lift ranking precision at the top of the daily list. Overall PR-AUC stays essentially unchanged (`0.2787` vs `0.2755`).

## Phase 2 — Applied AI layer

### Hybrid RAG (`ai/`)

`python -m ai.build_corpus` writes citation-ready documents into `ai.knowledge_documents`:

| `doc_type` | Count |
| --- | ---: |
| `sensor_profile` | 325 |
| `drainage_hotspot` | 27,059 |
| `borough_summary` | 6 |
| **total** | **27,390** |

Retrieval uses 384-d `pgvector` HNSW cosine search, Postgres `tsvector` GIN full-text search, and Reciprocal Rank Fusion (RRF). The default embedder is zero-key `LocalHashEmbedder`. Set `EMBEDDING_PROVIDER=openai` plus `EMBEDDING_API_KEY` / `OPENAI_API_KEY` to swap in an OpenAI-compatible endpoint.

### Read-only MCP tool server (`mcp_server/`)

```bash
python -m mcp_server.server
```

`FastMCP` over stdio. Every connection sets `default_transaction_read_only=on` and a `10s` statement timeout. SQL is 100% parameterized.

| Tool | Reads |
| --- | --- |
| `search_flood_knowledge` | Hybrid / vector / lexical RAG hits with citations |
| `get_sensor_vulnerability` | `marts.mart_sensor_vulnerability` |
| `get_drainage_hotspots` | `marts.mart_temporary_fix_hotspots` |
| `get_borough_summary` | `marts.mart_borough_flood_vs_311` |
| `predict_storm_flood_risk` | Calibrated HistGradientBoosting on latest `marts.mart_ml_flood_features` |

Resource `floodnet://warehouse/summary` returns table counts and latest dates. Cursor and Claude Desktop setup lives in [`mcp_server/README.md`](mcp_server/README.md).

### Automated CI eval harness (`evals/`)

Full-dataset run: **`27,390` docs**, **`18` golden queries**, `--profile full`.

| Mode | Recall@5 | MRR@5 | p50 latency |
| --- | ---: | ---: | ---: |
| Hybrid RRF | **`0.8806`** | **`0.9722`** | **`2.16 ms`** |
| Vector-only | `0.8583` | `0.9444` | `1.13 ms` |
| Lexical-only | `0.8250` | `0.9139` | `0.54 ms` |

Hybrid RRF leads both single-mode rankers on Recall@5 and MRR@5.

| MCP / safety check | Result |
| --- | --- |
| Citation / groundedness integrity | **`10/10` (`100%`)** |
| Read-only write guardrail | **pass** |
| Storm vs dry monotonicity | **`21.07%` vs `0.98%`** |

## Repository structure

```text
.
├── dbt/                          # dbt-postgres project: staging, marts, and tests
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── macros/generate_schema_name.sql
│   ├── models/staging/           # Silver views over raw FloodNet, 311, weather, tides, metadata
│   ├── models/marts/             # Gold star schema, vulnerability, temporary-fix, borough, ML features
│   └── tests/                    # Singular data-quality SQL tests
├── ingestion/
│   ├── socrata_extract.py        # Incremental Socrata loader into raw.flood_events
│   ├── unnest_readings.py        # Unnest profile arrays into raw.flood_readings
│   ├── nyc311_extract.py         # Incremental NYC 311 DEP Sewer loader
│   └── weather_tides_extract.py  # Open-Meteo, NOAA tides, and FloodNet sensor metadata
├── ml/
│   ├── spatial_311.py            # 500m Haversine helpers for nearby 311 features
│   └── train_flood_risk.py       # Chronological benchmark, calibration, --predict, A/B ablation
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
├── tests/                        # Offline unit tests for ingestion, ML, RAG, MCP, evals, Airflow
├── .github/workflows/ci.yml      # unit-tests and warehouse-integration jobs
├── docker-compose.yml            # Postgres by default; Airflow via orchestration profile
├── requirements.txt              # Python dependencies (Airflow stays in Docker)
├── .env.example                  # Documented local environment template
└── README.md
```

## Quickstart

Prerequisites: Docker Engine with Compose v2, Python 3.11+.

### 1. Docker Postgres (`pgvector/pg16`)

```bash
cp .env.example .env
docker compose up -d
docker compose ps
docker compose exec postgres psql -U floodnet -d floodnet -c '\dn'
docker compose exec postgres psql -U floodnet -d floodnet -c '\dx'
```

Defaults bind Postgres to `127.0.0.1:5432` with database `floodnet`. Stop the stack with `docker compose down`. Data persists in the named volume `nyc_floodnet_postgres_data` until `docker compose down -v`.

### 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
set -a && source .env && set +a
```

### 3. Extractors

```bash
# FloodNet events (aq7i-eu5q) into raw.flood_events
python -m ingestion.socrata_extract
python -m ingestion.socrata_extract --full-refresh

# Unnest minute-level profiles into raw.flood_readings
python -m ingestion.unnest_readings

# NYC 311 DEP Sewer tickets (erm2-nwe9) from the 2020-10-01 historical floor
python -m ingestion.nyc311_extract
python -m ingestion.nyc311_extract --full-refresh

# Open-Meteo weather, NOAA Battery tides, and FloodNet sensor metadata (kb2e-tjy3)
python -m ingestion.weather_tides_extract --since 2020-11-01 --end-date 2026-11-30 --full-refresh
```

Smoke-test flags: `--limit` / `--max-rows` on the Socrata loaders, `--limit` on unnest, `--skip-sensor-metadata` on weather/tides.

### 4. dbt star schema and marts

```bash
dbt build --project-dir dbt --profiles-dir dbt
dbt test --project-dir dbt --profiles-dir dbt
```

Star schema and marts:

- `staging.stg_flood_events` / `staging.stg_flood_readings`: cleaned Silver views
- `staging.stg_nyc311_drainage`, `staging.stg_nyc_daily_weather`, `staging.stg_nyc_daily_tides`, `staging.stg_floodnet_sensor_metadata`
- `marts.dim_sensor`, `marts.dim_date`, `marts.fct_flood_events`, `marts.fct_flood_readings`
- `marts.mart_sensor_vulnerability`: one row per sensor with a 0–100 `vulnerability_score`
- `marts.mart_temporary_fix_hotspots`: repeat-after-close 311 drainage locations
- `marts.mart_borough_flood_vs_311`: borough FloodNet vs 311 comparison
- `marts.mart_ml_flood_features`: leak-free daily flood-risk features on post-install sensor-days

### 5. Calibrated ML and storm prediction

```bash
python -m ml.train_flood_risk --split-date 2026-01-01
python -m ml.train_flood_risk --predict --rain-mm 40 --tide-ft 6.5 --top-n 10
```

The trainer splits on `obs_date`, reports PR-AUC / ROC-AUC / Brier / Top-20 metrics, and prints the 500m 311 A/B ablation. `--predict` fits the calibrated booster on all available feature rows and ranks sensors for the rain/tide scenario. Details: [`ml/README.md`](ml/README.md).

### 6. Hybrid RAG corpus and search

```bash
python -m ai.build_corpus
python -m ai.hybrid_search --query "Which Queens sensors flood most during high tides?" --top-k 5 --mode hybrid
python -m ai.hybrid_search --query "Bronx repeat 311 catch basin hotspots" --borough Bronx --doc-type drainage_hotspot --json
```

`--mode` accepts `vector`, `lexical`, or `hybrid` (default). Optional `--borough` and `--doc-type` filters are bound as SQL parameters.

### 7. Read-only MCP server

```bash
python -m mcp_server.server
```

Keep Postgres running before an MCP host starts the process. Ready-to-paste `mcp.json` snippets are in [`mcp_server/README.md`](mcp_server/README.md).

### 8. Eval harness

```bash
python -m evals.run_evals --profile full --output eval_report.json
python -m evals.run_evals --profile ci --min-hybrid-recall 0.50 --min-hybrid-mrr 0.50 --min-groundedness 1.0
```

`--profile full` scores the local warehouse corpus. `--profile ci` stays stable on the bounded GitHub Actions fixture. The runner exits `1` if any quality gate fails.

## Airflow orchestration

Apache Airflow is isolated to Docker. It is not installed by `requirements.txt`.

```bash
cp .env.example .env
docker compose --profile orchestration up -d
```

Open [http://localhost:8080](http://localhost:8080) and sign in with `admin` / `admin` (override `AIRFLOW_WWW_USER_USERNAME` and `AIRFLOW_WWW_USER_PASSWORD` in `.env`).

The DAG `nyc_floodnet_daily_pipeline` runs `@daily` with `catchup=False`, `max_active_runs=1`, and two retries five minutes apart:

```text
extract_socrata_events >> unnest_flood_readings >> dbt_build_and_test
extract_nyc311_drainage >> dbt_build_and_test
extract_weather_tides >> dbt_build_and_test
```

`extract_nyc311_drainage` runs `python -m ingestion.nyc311_extract --max-rows 5000`. `extract_weather_tides` runs `python -m ingestion.weather_tides_extract`. Inside the Compose network the warehouse host is `postgres`.

```bash
docker compose --profile orchestration exec airflow \
  airflow dags trigger nyc_floodnet_daily_pipeline
```

## GitHub Actions CI

`.github/workflows/ci.yml` runs on `push` to `main` and on `pull_request` targeting `main`.

1. **unit-tests**: Python 3.12, `pip install -r requirements.txt`, `pytest -v` (**`154/154`**)
2. **warehouse-integration**: `pgvector/pgvector:pg16` service on port 5432, schema init, bounded Socrata smoke load with offline fixture fallback, `unnest_readings`, bounded NYC 311 smoke load, weather/tides fixture load, `dbt build` twice, duplicate-key assertions, `ai.build_corpus`, smoke `ai.hybrid_search`, live read-only MCP smoke, and `python -m evals.run_evals --profile ci`

The offline fallback keeps CI green if Socrata is temporarily unavailable.

## Tests

Unit tests mock HTTP and do not need a live API, Postgres, or Apache Airflow:

```bash
pytest -v
```

Warehouse quality checks run with dbt after the raw tables are loaded:

```bash
set -a && source .env && set +a
dbt test --project-dir dbt --profiles-dir dbt
```

## Dataset links

- **FloodNet events:** `aq7i-eu5q` — `https://data.cityofnewyork.us/resource/aq7i-eu5q.json`
- **FloodNet sensor metadata:** `kb2e-tjy3` — `https://data.cityofnewyork.us/resource/kb2e-tjy3.json`
- **NYC 311 DEP Sewer:** `erm2-nwe9` — `https://data.cityofnewyork.us/resource/erm2-nwe9.json` (`agency='DEP'`, `complaint_type='Sewer'`)
- **Open-Meteo Archive:** `https://archive-api.open-meteo.com/v1/archive` (NYC `40.7128`, `-74.0060`)
- **NOAA CO-OPS Battery tides:** station `8518750`, product `high_low`

## Roadmap

### Phase 1 — Data engineering and calibrated ML

- [x] Dockerized Postgres/pgvector, schemas, and repo layout
- [x] Incremental Python ingestion from Socrata into `raw.flood_events`
- [x] Unnest `flood_profile_depth_inches` / `flood_profile_time_secs` into `raw.flood_readings`
- [x] dbt staging, star schema, `mart_sensor_vulnerability`, and tests
- [x] Airflow orchestration, GitHub Actions CI, and full-dataset benchmarks
- [x] NYC 311 DEP drainage extractor, temporary-fix detector marts, and Airflow/CI integration
- [x] Open-Meteo weather, NOAA Battery tides, and FloodNet sensor metadata (`kb2e-tjy3`)
- [x] Leak-free `mart_ml_flood_features`, exposure-bias fix, calibrated HistGradientBoosting, and `--predict`
- [x] Full historical NYC 311 pull and leak-free 500m rolling 311 A/B ablation

### Phase 2 — Applied AI

- [x] Phase 2A: pgvector + Postgres full-text hybrid RAG with Reciprocal Rank Fusion (`27,390` docs)
- [x] Phase 2B: read-only FastMCP tool server (5 tools) over the warehouse, RAG corpus, and flood-risk model
- [x] Phase 2C: automated CI eval harness for hybrid retrieval and MCP groundedness (`154/154` `pytest`)
