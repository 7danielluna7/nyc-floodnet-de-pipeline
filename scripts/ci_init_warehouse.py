"""Apply sql/01_init.sql to the CI or local Postgres warehouse."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.socrata_extract import load_database_config

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
INIT_SQL_PATHS = (
    SQL_DIR / "01_init.sql",
    SQL_DIR / "02_ai_rag.sql",
)


def main() -> int:
    load_dotenv()
    config = load_database_config()
    with psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            for sql_path in INIT_SQL_PATHS:
                cur.execute(sql_path.read_text(encoding="utf-8"))
                print(f"initialized_warehouse sql={sql_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
