# Flood risk ML pipeline

Leak-free daily flood-risk features and a chronological train/test benchmark on top of the FloodNet warehouse.

## Extract weather, tides, and sensor coordinates

```bash
python -m ingestion.weather_tides_extract --since 2020-11-01 --end-date 2026-11-30 --full-refresh
```

This upserts `raw.nyc_daily_weather`, `raw.nyc_daily_tides`, and `raw.floodnet_sensor_metadata`. Incremental runs omit `--since` / `--full-refresh` and restart from `MAX(obs_date)`.

## Build the gold feature mart

```bash
dbt build --project-dir dbt --profiles-dir dbt
```

`marts.mart_ml_flood_features` is grained on `(sensor_id, obs_date)`. Historical sensor features use only prior days (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` or a `< obs_date` range). Same-day rainfall, wind, and tides are storm triggers, not labels.

## Train and compare models

```bash
python -m ml.train_flood_risk --split-date 2026-01-01
```

The trainer splits on `obs_date`, then reports PR-AUC, ROC-AUC, and Top-20 precision/recall for:

1. Static baseline ranked by `prior_flood_count`
2. Balanced logistic regression
3. Histogram gradient boosting
