-- Zero-leakage checks for historical sensor features.
-- 1) Each sensor's first obs_date must have prior_flood_count = 0 and zero rates.
-- 2) prior_flood_count must equal the sum of event_count_on_date on strictly earlier days.
-- 3) On the sensor's first active day, days_sensor_active must be 0 and priors must be 0.

WITH first_dates AS (
    SELECT
        sensor_id,
        MIN(obs_date) AS first_obs_date
    FROM {{ ref('mart_ml_flood_features') }}
    GROUP BY sensor_id
),

first_day_leaks AS (
    SELECT
        features.sensor_id,
        features.obs_date,
        features.prior_flood_count,
        'first_obs_date_prior_flood_count' AS leak_reason
    FROM {{ ref('mart_ml_flood_features') }} AS features
    INNER JOIN first_dates
        ON features.sensor_id = first_dates.sensor_id
       AND features.obs_date = first_dates.first_obs_date
    WHERE features.prior_flood_count <> 0
       OR features.prior_flood_count_30d <> 0
       OR features.prior_flood_count_90d <> 0
       OR features.prior_flood_rate_per_year <> 0
       OR features.prior_flood_rate_30d <> 0
       OR features.prior_flood_rate_90d <> 0
),

first_active_day_leaks AS (
    SELECT
        features.sensor_id,
        features.obs_date,
        features.prior_flood_count,
        'first_active_day_leakage' AS leak_reason
    FROM {{ ref('mart_ml_flood_features') }} AS features
    WHERE features.obs_date = features.sensor_first_active_date
      AND (
            features.days_sensor_active <> 0
         OR features.prior_flood_count <> 0
         OR features.prior_flood_count_30d <> 0
         OR features.prior_flood_count_90d <> 0
         OR features.prior_flood_rate_per_year <> 0
         OR features.prior_flood_rate_30d <> 0
         OR features.prior_flood_rate_90d <> 0
      )
),

recomputed AS (
    SELECT
        sensor_id,
        obs_date,
        prior_flood_count,
        COALESCE(
            SUM(event_count_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS expected_prior_flood_count
    FROM {{ ref('mart_ml_flood_features') }}
),

window_leaks AS (
    SELECT
        sensor_id,
        obs_date,
        prior_flood_count,
        'prior_flood_count_includes_same_day_or_future' AS leak_reason
    FROM recomputed
    WHERE prior_flood_count <> expected_prior_flood_count
)

SELECT * FROM first_day_leaks
UNION ALL
SELECT * FROM first_active_day_leaks
UNION ALL
SELECT * FROM window_leaks
