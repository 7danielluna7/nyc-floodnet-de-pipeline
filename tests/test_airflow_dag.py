"""Offline tests for the FloodNet Airflow DAG. Apache Airflow is not required."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import types
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = REPO_ROOT / "orchestration" / "dags" / "floodnet_pipeline_dag.py"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"

EXPECTED_TASKS = (
    "extract_socrata_events",
    "unnest_flood_readings",
    "extract_nyc311_drainage",
    "extract_weather_tides",
    "dbt_build_and_test",
)
SECRET_PATTERNS = (
    re.compile(r"floodnet_dev_password"),
    re.compile(r"SOCRATA_APP_TOKEN\s*=\s*['\"][^'\"]+['\"]"),
    re.compile(r"POSTGRES_PASSWORD\s*=\s*['\"][^'\"]+['\"]"),
    re.compile(r"aws_secret_access_key", re.IGNORECASE),
    re.compile(r"BEGIN (RSA |OPENSSH )?PRIVATE KEY"),
)


def _load_dag_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "floodnet_pipeline_dag",
        DAG_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_airflow(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a tiny Airflow stand-in so the DAG file can be imported."""
    created: dict[str, Any] = {"tasks": {}, "dag": None}

    class FakeDAG:
        def __init__(self, dag_id: str, **kwargs: Any) -> None:
            self.dag_id = dag_id
            self.schedule = kwargs.get("schedule")
            self.catchup = kwargs.get("catchup")
            self.max_active_runs = kwargs.get("max_active_runs")
            self.default_args = kwargs.get("default_args") or {}
            self.start_date = kwargs.get("start_date")
            self.task_dict: dict[str, Any] = {}
            created["dag"] = self

        def __enter__(self) -> FakeDAG:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeBashOperator:
        def __init__(self, task_id: str, bash_command: str, **kwargs: Any) -> None:
            self.task_id = task_id
            self.bash_command = bash_command
            self.kwargs = kwargs
            self.downstream_task_ids: list[str] = []
            created["tasks"][task_id] = self
            dag = created.get("dag")
            if dag is not None:
                dag.task_dict[task_id] = self

        def __rshift__(self, other: FakeBashOperator) -> FakeBashOperator:
            self.downstream_task_ids.append(other.task_id)
            return other

    airflow_module = types.ModuleType("airflow")
    airflow_module.DAG = FakeDAG  # type: ignore[attr-defined]
    operators_module = types.ModuleType("airflow.operators")
    bash_module = types.ModuleType("airflow.operators.bash")
    bash_module.BashOperator = FakeBashOperator  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "airflow", airflow_module)
    monkeypatch.setitem(sys.modules, "airflow.operators", operators_module)
    monkeypatch.setitem(sys.modules, "airflow.operators.bash", bash_module)
    return created


def test_dag_file_parses_with_ast_and_has_no_syntax_errors() -> None:
    source = DAG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(DAG_PATH))
    assert isinstance(tree, ast.Module)
    assert DAG_PATH.is_file()


def test_dag_file_contains_no_hardcoded_secrets() -> None:
    source = DAG_PATH.read_text(encoding="utf-8")
    for pattern in SECRET_PATTERNS:
        assert pattern.search(source) is None, f"possible secret matched {pattern.pattern}"
    lowered = source.lower()
    assert "password=" not in lowered
    assert "api_key" not in lowered


def test_requirements_txt_does_not_install_apache_airflow() -> None:
    requirements = REQUIREMENTS_PATH.read_text(encoding="utf-8").lower()
    assert "apache-airflow" not in requirements
    assert "apache_airflow" not in requirements


def test_dag_spec_schedule_retries_and_task_order() -> None:
    module = _load_dag_module()
    spec = module.DAG_SPEC

    assert spec["dag_id"] == "nyc_floodnet_daily_pipeline"
    assert spec["schedule"] == "@daily"
    assert spec["catchup"] is False
    assert spec["max_active_runs"] == 1
    assert spec["default_args"]["retries"] == 2
    assert spec["default_args"]["retry_delay_minutes"] == 5
    assert spec["tasks"] == list(EXPECTED_TASKS)
    assert spec["dependencies"] == [
        ["extract_socrata_events", "unnest_flood_readings"],
        ["unnest_flood_readings", "dbt_build_and_test"],
        ["extract_nyc311_drainage", "dbt_build_and_test"],
        ["extract_weather_tides", "dbt_build_and_test"],
    ]
    assert module.DEFAULT_ARGS["retries"] == 2
    assert module.DEFAULT_ARGS["retry_delay"] == timedelta(minutes=5)
    assert module.CATCHUP is False
    assert module.MAX_ACTIVE_RUNS == 1
    assert module.SCHEDULE == "@daily"


def test_dag_spec_commands_use_project_modules_and_dbt_paths() -> None:
    module = _load_dag_module()
    commands = module.task_bash_commands("/opt/airflow/project")

    assert "python -m ingestion.socrata_extract" in commands["extract_socrata_events"]
    assert "cd /opt/airflow/project" in commands["extract_socrata_events"]
    assert "python -m ingestion.unnest_readings" in commands["unnest_flood_readings"]
    assert (
        "python -m ingestion.nyc311_extract --max-rows 5000"
        in commands["extract_nyc311_drainage"]
    )
    assert "python -m ingestion.weather_tides_extract" in commands["extract_weather_tides"]
    assert (
        "dbt build --project-dir /opt/airflow/project/dbt "
        "--profiles-dir /opt/airflow/project/dbt"
    ) in commands["dbt_build_and_test"]


def test_mocked_airflow_import_builds_parallel_bash_dag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_airflow(monkeypatch)
    monkeypatch.setenv("FLOODNET_PROJECT_DIR", "/opt/airflow/project")
    monkeypatch.setenv("POSTGRES_HOST", "postgres")
    monkeypatch.setenv("POSTGRES_USER", "floodnet")
    monkeypatch.setenv("POSTGRES_DB", "floodnet")
    monkeypatch.setenv("POSTGRES_PORT", "5432")

    module = _load_dag_module()
    dag = module.build_dag()

    assert dag is not None
    assert dag.dag_id == "nyc_floodnet_daily_pipeline"
    assert dag.schedule == "@daily"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert dag.default_args["retries"] == 2
    assert dag.default_args["retry_delay"] == timedelta(minutes=5)
    assert list(created["tasks"]) == list(EXPECTED_TASKS)

    extract = created["tasks"]["extract_socrata_events"]
    unnest = created["tasks"]["unnest_flood_readings"]
    nyc311 = created["tasks"]["extract_nyc311_drainage"]
    weather = created["tasks"]["extract_weather_tides"]
    dbt = created["tasks"]["dbt_build_and_test"]
    assert extract.downstream_task_ids == ["unnest_flood_readings"]
    assert unnest.downstream_task_ids == ["dbt_build_and_test"]
    assert nyc311.downstream_task_ids == ["dbt_build_and_test"]
    assert weather.downstream_task_ids == ["dbt_build_and_test"]
    assert dbt.downstream_task_ids == []
    assert "python -m ingestion.socrata_extract" in extract.bash_command
    assert "python -m ingestion.unnest_readings" in unnest.bash_command
    assert "python -m ingestion.nyc311_extract --max-rows 5000" in nyc311.bash_command
    assert "python -m ingestion.weather_tides_extract" in weather.bash_command
    assert "dbt build --project-dir /opt/airflow/project/dbt" in dbt.bash_command
    assert extract.kwargs["append_env"] is True
    assert extract.kwargs["env"]["POSTGRES_HOST"] == "postgres"


def test_warehouse_task_env_passes_optional_socrata_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_dag_module()
    monkeypatch.setenv("POSTGRES_HOST", "postgres")
    monkeypatch.setenv("SOCRATA_APP_TOKEN", "token-from-environment")
    env = module.warehouse_task_env()
    assert env["POSTGRES_HOST"] == "postgres"
    assert env["SOCRATA_APP_TOKEN"] == "token-from-environment"
