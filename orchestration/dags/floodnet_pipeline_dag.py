"""Daily Airflow DAG for the NYC FloodNet warehouse pipeline.

The DAG definition is intentionally thin: each task shells out to the same
commands used for local runs. ``DAG_SPEC`` is a pure-Python description of the
DAG so unit tests can validate schedule, retries, and task order without
installing Apache Airflow.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any

DAG_ID = "nyc_floodnet_daily_pipeline"
SCHEDULE = "@daily"
CATCHUP = False
MAX_ACTIVE_RUNS = 1
START_DATE = datetime(2024, 1, 1)
DEFAULT_PROJECT_DIR = "/opt/airflow/project"
DEFAULT_ARGS: dict[str, Any] = {
    "owner": "floodnet",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

TASK_EXTRACT = "extract_socrata_events"
TASK_UNNEST = "unnest_flood_readings"
TASK_NYC311 = "extract_nyc311_drainage"
TASK_WEATHER_TIDES = "extract_weather_tides"
TASK_DBT = "dbt_build_and_test"
TASK_ORDER = (TASK_EXTRACT, TASK_UNNEST, TASK_NYC311, TASK_WEATHER_TIDES, TASK_DBT)
TASK_DEPENDENCIES = (
    (TASK_EXTRACT, TASK_UNNEST),
    (TASK_UNNEST, TASK_DBT),
    (TASK_NYC311, TASK_DBT),
    (TASK_WEATHER_TIDES, TASK_DBT),
)

WAREHOUSE_ENV_KEYS = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "SOCRATA_APP_TOKEN",
    "FLOODNET_PROJECT_DIR",
    "PYTHONPATH",
)


def project_dir() -> str:
    """Return the mounted project root used by BashOperator commands."""
    return os.environ.get("FLOODNET_PROJECT_DIR", DEFAULT_PROJECT_DIR)


def _runtime_prefix() -> str:
    """Make Airflow image user-site packages visible to BashOperator shells."""
    return (
        "export PATH=\"/home/airflow/.local/bin:/usr/local/bin:$PATH\" && "
        "export PYTHONPATH=\"${FLOODNET_PROJECT_DIR:-/opt/airflow/project}:"
        "/home/airflow/.local/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}\" && "
    )


def task_bash_commands(root: str | None = None) -> dict[str, str]:
    """Return the shell command for each pipeline task."""
    resolved_root = root or project_dir()
    dbt_dir = f"{resolved_root}/dbt"
    return {
        TASK_EXTRACT: (
            f"{_runtime_prefix()}cd {resolved_root} && python -m ingestion.socrata_extract"
        ),
        TASK_UNNEST: (
            f"{_runtime_prefix()}cd {resolved_root} && python -m ingestion.unnest_readings"
        ),
        TASK_NYC311: (
            f"{_runtime_prefix()}cd {resolved_root} && "
            "python -m ingestion.nyc311_extract --max-rows 5000"
        ),
        TASK_WEATHER_TIDES: (
            f"{_runtime_prefix()}cd {resolved_root} && "
            "python -m ingestion.weather_tides_extract"
        ),
        TASK_DBT: (
            f"{_runtime_prefix()}dbt build --project-dir {dbt_dir} --profiles-dir {dbt_dir}"
        ),
    }


def warehouse_task_env() -> dict[str, str]:
    """Pass through warehouse credentials and the optional Socrata token."""
    env: dict[str, str] = {}
    for key in WAREHOUSE_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            env[key] = value
    env.setdefault("FLOODNET_PROJECT_DIR", project_dir())
    env.setdefault(
        "PYTHONPATH",
        f"{project_dir()}:/home/airflow/.local/lib/python3.12/site-packages",
    )
    return env


DAG_SPEC: dict[str, Any] = {
    "dag_id": DAG_ID,
    "schedule": SCHEDULE,
    "catchup": CATCHUP,
    "max_active_runs": MAX_ACTIVE_RUNS,
    "start_date": START_DATE.isoformat(),
    "default_args": {
        "owner": DEFAULT_ARGS["owner"],
        "depends_on_past": DEFAULT_ARGS["depends_on_past"],
        "retries": DEFAULT_ARGS["retries"],
        "retry_delay_minutes": 5,
    },
    "tasks": list(TASK_ORDER),
    "dependencies": [list(edge) for edge in TASK_DEPENDENCIES],
    "commands": task_bash_commands(DEFAULT_PROJECT_DIR),
}


def build_dag() -> Any:
    """Construct the Airflow DAG. Imported lazily so unit tests stay Airflow-free."""
    from airflow import DAG
    from airflow.operators.bash import BashOperator

    commands = task_bash_commands()
    task_env = warehouse_task_env()
    root = project_dir()

    with DAG(
        dag_id=DAG_ID,
        description=(
            "Extract FloodNet events, NYC 311 DEP drainage tickets, and "
            "daily weather/tides, unnest readings, and build/test the dbt "
            "star schema, marts, and ML feature table."
        ),
        schedule=SCHEDULE,
        start_date=START_DATE,
        catchup=CATCHUP,
        max_active_runs=MAX_ACTIVE_RUNS,
        default_args=DEFAULT_ARGS,
        tags=["floodnet", "nyc", "warehouse", "nyc311", "weather", "ml"],
    ) as dag:
        extract_socrata_events = BashOperator(
            task_id=TASK_EXTRACT,
            bash_command=commands[TASK_EXTRACT],
            cwd=root,
            env=task_env,
            append_env=True,
        )
        unnest_flood_readings = BashOperator(
            task_id=TASK_UNNEST,
            bash_command=commands[TASK_UNNEST],
            cwd=root,
            env=task_env,
            append_env=True,
        )
        extract_nyc311_drainage = BashOperator(
            task_id=TASK_NYC311,
            bash_command=commands[TASK_NYC311],
            cwd=root,
            env=task_env,
            append_env=True,
        )
        extract_weather_tides = BashOperator(
            task_id=TASK_WEATHER_TIDES,
            bash_command=commands[TASK_WEATHER_TIDES],
            cwd=root,
            env=task_env,
            append_env=True,
        )
        dbt_build_and_test = BashOperator(
            task_id=TASK_DBT,
            bash_command=commands[TASK_DBT],
            cwd=root,
            env=task_env,
            append_env=True,
        )
        extract_socrata_events >> unnest_flood_readings
        unnest_flood_readings >> dbt_build_and_test
        extract_nyc311_drainage >> dbt_build_and_test
        extract_weather_tides >> dbt_build_and_test

    return dag


def _airflow_is_installed() -> bool:
    """Return True only when a real Airflow install can construct operators.

    The repository also has a placeholder ``airflow/`` directory, which can be
    imported as a namespace package. Checking for ``DAG`` avoids that false hit.
    """
    try:
        from airflow import DAG  # noqa: F401
        from airflow.operators.bash import BashOperator  # noqa: F401
    except ImportError:
        return False
    return True


# Airflow discovers DAG objects at import time. Local pytest stays Airflow-free.
dag = build_dag() if _airflow_is_installed() else None
