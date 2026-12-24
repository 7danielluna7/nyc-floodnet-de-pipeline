# Airflow image for the optional Compose orchestration profile.
# apache-airflow stays isolated here and is not added to requirements.txt.
FROM apache/airflow:2.10.4-python3.12

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# The official image requires pip installs as the airflow user.
USER airflow
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

COPY orchestration/entrypoint.sh /entrypoint.sh
USER root
RUN chmod 755 /entrypoint.sh
USER airflow

ENTRYPOINT ["/entrypoint.sh"]
