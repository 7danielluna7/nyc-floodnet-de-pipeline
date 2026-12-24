#!/usr/bin/env bash
# Initialize a local Airflow standalone process for the Compose orchestration profile.
set -euo pipefail

export AIRFLOW_HOME="${AIRFLOW_HOME:-/opt/airflow}"
PROJECT_DIR="${FLOODNET_PROJECT_DIR:-/opt/airflow/project}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${AIRFLOW_HOME}/logs" "${AIRFLOW_HOME}/dags"

airflow db migrate

# Local-only UI login. Override with AIRFLOW_WWW_USER_* in Compose/.env.
airflow users create \
  --username "${_AIRFLOW_WWW_USER_USERNAME:-admin}" \
  --password "${_AIRFLOW_WWW_USER_PASSWORD:-admin}" \
  --firstname FloodNet \
  --lastname Admin \
  --role Admin \
  --email admin@floodnet.local \
  >/dev/null 2>&1 || true

# Starts scheduler, webserver, and triggerer. UI: http://localhost:8080
exec airflow standalone
