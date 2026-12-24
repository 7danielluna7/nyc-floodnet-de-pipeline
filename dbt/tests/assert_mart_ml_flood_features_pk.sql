-- Composite grain uniqueness for the ML feature mart.
SELECT
    sensor_id,
    obs_date
FROM {{ ref('mart_ml_flood_features') }}
GROUP BY sensor_id, obs_date
HAVING COUNT(*) > 1
