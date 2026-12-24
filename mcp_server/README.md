# Read-only FloodNet MCP server

Phase 2B exposes the FloodNet warehouse, hybrid RAG corpus, and calibrated flood-risk model as a **read-only** [Model Context Protocol](https://modelcontextprotocol.io) server. Cursor, Claude Desktop, and other MCP hosts launch it over stdio:

```bash
python -m mcp_server.server
```

The process never accepts arbitrary SQL. Every query is parameterized, every connection is opened with `default_transaction_read_only=on` and a 10-second statement timeout, and tool inputs are validated before they reach Postgres.

## Quickstart

```bash
cp .env.example .env
docker compose up -d
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# After ingestion + dbt build + corpus build:
python -m ai.build_corpus
python -m mcp_server.server
```

The server reads `POSTGRES_*` (pipeline default) or libpq `PG*` variables:

| Variable | Alias | Default |
| --- | --- | --- |
| `POSTGRES_HOST` | `PGHOST` | `127.0.0.1` |
| `POSTGRES_PORT` | `PGPORT` | `5432` |
| `POSTGRES_DB` | `PGDATABASE` | `floodnet` |
| `POSTGRES_USER` | `PGUSER` | `floodnet` |
| `POSTGRES_PASSWORD` | `PGPASSWORD` | `floodnet_dev_password` |

## Tools

| Tool | What it returns |
| --- | --- |
| `search_flood_knowledge` | Hybrid / vector / lexical RAG hits with citations (`doc_id`, `rrf_score`, `snippet`, …) |
| `get_sensor_vulnerability` | Sensors from `marts.mart_sensor_vulnerability` ordered by flood count and vulnerability |
| `get_drainage_hotspots` | Repeat-after-close NYC 311 DEP Sewer addresses from `marts.mart_temporary_fix_hotspots` |
| `get_borough_summary` | Borough FloodNet vs 311 comparison from `marts.mart_borough_flood_vs_311` |
| `predict_storm_flood_risk` | Calibrated flood probabilities for a `rain_mm` / `tide_ft` scenario |

Input guardrails: `top_k` is `1..25`, `borough` must be one of the five NYC boroughs (case-insensitive), `mode` is `hybrid` / `vector` / `lexical`, `rain_mm` is `0..500`, `tide_ft` is `0..20`, and `query` must be non-empty and at most 500 characters.

## Resource

`floodnet://warehouse/summary` returns a compact JSON overview of available tables, row counts, and latest data dates.

## Cursor `mcp.json`

Paste into Cursor MCP settings (`.cursor/mcp.json` in the project, or the user-level MCP config). Replace `cwd` with the absolute path of this repository.

```json
{
  "mcpServers": {
    "nyc-floodnet": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/nyc-floodnet-de-pipeline",
      "env": {
        "PGHOST": "127.0.0.1",
        "PGPORT": "5432",
        "PGDATABASE": "floodnet",
        "PGUSER": "floodnet",
        "PGPASSWORD": "floodnet_dev_password"
      }
    }
  }
}
```

If the virtualenv interpreter is required, set `"command"` to the absolute path of `.venv/bin/python`.

## Claude Desktop

Paste into `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "nyc-floodnet": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/nyc-floodnet-de-pipeline",
      "env": {
        "PGHOST": "127.0.0.1",
        "PGPORT": "5432",
        "PGDATABASE": "floodnet",
        "PGUSER": "floodnet",
        "PGPASSWORD": "floodnet_dev_password"
      }
    }
  }
}
```

Restart Claude Desktop after saving the file. Keep Postgres running (`docker compose up -d`) before the host starts the server.
