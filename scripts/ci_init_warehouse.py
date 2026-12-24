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

INIT_SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "01_init.sql"


def main() -> int:
    load_dotenv()
    config = load_database_config()
    sql = INIT_SQL_PATH.read_text(encoding="utf-8")
    with psycopg.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        dbname=config.dbname,
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
    print(f"initialized_warehouse sql={INIT_SQL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
