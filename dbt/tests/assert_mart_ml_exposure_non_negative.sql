-- Exposure and rate features must stay non-negative after the install-date filter.
SELECT
    sensor_id,
    obs_date,
    days_sensor_active,
    prior_flood_rate_per_year
FROM {{ ref('mart_ml_flood_features') }}
WHERE days_sensor_active < 0
   OR prior_flood_rate_per_year < 0
   OR prior_flood_rate_30d < 0
   OR prior_flood_rate_90d < 0
   OR obs_date < sensor_first_active_date
