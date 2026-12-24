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

`marts.mart_ml_flood_features` is grained on `(sensor_id, obs_date)` and keeps only dates on or after each sensor's first active day (`LEAST(date_deployed, first_flood_date)`). Historical sensor features use only prior days (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` or a `< obs_date` range). Same-day rainfall, wind, and tides are storm triggers, not labels. Rate features (`prior_flood_rate_per_year`, `prior_flood_rate_30d`, `prior_flood_rate_90d`) normalize flood history by exposure.

Nearby NYC 311 DEP Sewer features are leak-free sensor-level counts within 500 meters of each sensor's coordinates. Tickets are matched with a bounding-box prefilter plus Haversine distance, aggregated to `(sensor_id, ticket_date)`, then rolled with `ROWS BETWEEN N PRECEDING AND 1 PRECEDING` so the observation date itself is excluded:

- `nearby_311_tickets_500m_7d`
- `nearby_311_tickets_500m_30d`
- `nearby_311_tickets_500m_90d`
- `nearby_311_catch_basin_500m_30d`

## Train and compare models

```bash
python -m ml.train_flood_risk --split-date 2026-01-01
```

The trainer splits on `obs_date`, then reports PR-AUC, ROC-AUC, Brier score, and Top-20 precision/recall for:

1. Static baseline ranked by `prior_flood_count`
2. Balanced logistic regression
3. Unweighted histogram gradient boosting with chronological probability calibration on the last slice of the training window

The same command also prints an A/B ablation of the PR #10 feature set versus the PR #11 500m rolling 311 features on the full 2026 holdout and on the 311-covered 2026 holdout through `max(created_date)`.

## Predict a rain/tide scenario

```bash
python -m ml.train_flood_risk --predict --rain-mm 40 --tide-ft 6.5 --top-n 10
```

`--predict` fits the calibrated booster on all available feature rows, applies the scenario to each sensor's latest active state, and prints the Top N corners with calibrated risk percentages.
