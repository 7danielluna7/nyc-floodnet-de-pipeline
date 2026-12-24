-- Prove nearby 311 features are strictly prior to obs_date and that the
-- post-install ML spine row count is unchanged by the spatial left join.

WITH sensor_first_flood AS (
    SELECT
        sensor_id,
        MIN(flood_start_time)::DATE AS first_flood_date
    FROM {{ ref('fct_flood_events') }}
    GROUP BY sensor_id
),

sensors AS (
    SELECT
        sensors.sensor_id,
        metadata.latitude,
        metadata.longitude,
        CASE
            WHEN metadata.date_deployed IS NOT NULL
             AND first_flood.first_flood_date IS NOT NULL
                THEN LEAST(metadata.date_deployed, first_flood.first_flood_date)
            ELSE COALESCE(metadata.date_deployed, first_flood.first_flood_date)
        END AS sensor_first_active_date
    FROM {{ ref('dim_sensor') }} AS sensors
    LEFT JOIN {{ ref('stg_floodnet_sensor_metadata') }} AS metadata
        ON sensors.sensor_id = metadata.sensor_id
    LEFT JOIN sensor_first_flood AS first_flood
        ON sensors.sensor_id = first_flood.sensor_id
),

flood_bounds AS (
    SELECT
        MIN(flood_start_time)::DATE AS min_obs_date,
        MAX(flood_start_time)::DATE AS max_obs_date
    FROM {{ ref('stg_flood_events') }}
),

obs_window AS (
    SELECT weather.obs_date
    FROM {{ ref('stg_nyc_daily_weather') }} AS weather
    CROSS JOIN flood_bounds
    WHERE flood_bounds.min_obs_date IS NOT NULL
      AND weather.obs_date BETWEEN flood_bounds.min_obs_date AND flood_bounds.max_obs_date
),

expected_post_install AS (
    SELECT COUNT(*) AS expected_rows
    FROM sensors
    CROSS JOIN obs_window
    WHERE sensors.sensor_first_active_date IS NOT NULL
      AND obs_window.obs_date >= sensors.sensor_first_active_date
),

actual_mart AS (
    SELECT COUNT(*) AS mart_rows
    FROM {{ ref('mart_ml_flood_features') }}
),

row_count_mismatch AS (
    SELECT
        'row_count_mismatch'::TEXT AS leak_reason,
        actual_mart.mart_rows,
        expected_post_install.expected_rows AS spine_rows
    FROM actual_mart
    CROSS JOIN expected_post_install
    WHERE actual_mart.mart_rows <> expected_post_install.expected_rows
),

tickets_geo AS (
    SELECT
        unique_key,
        created_date::DATE AS ticket_date,
        latitude,
        longitude,
        CASE
            WHEN descriptor ILIKE '%Catch Basin%' THEN 1
            ELSE 0
        END AS is_catch_basin
    FROM {{ ref('stg_nyc311_drainage') }}
    WHERE latitude IS NOT NULL
      AND longitude IS NOT NULL
),

sensor_coords AS (
    SELECT DISTINCT
        sensor_id,
        latitude,
        longitude
    FROM sensors
    WHERE latitude IS NOT NULL
      AND longitude IS NOT NULL
),

nearby_pairs AS (
    SELECT
        sensor_coords.sensor_id,
        tickets_geo.ticket_date,
        tickets_geo.unique_key,
        tickets_geo.is_catch_basin,
        (
            6371000.0 * 2.0 * ASIN(
                SQRT(
                    POWER(SIN(RADIANS(tickets_geo.latitude - sensor_coords.latitude) / 2.0), 2)
                    + COS(RADIANS(sensor_coords.latitude))
                    * COS(RADIANS(tickets_geo.latitude))
                    * POWER(SIN(RADIANS(tickets_geo.longitude - sensor_coords.longitude) / 2.0), 2)
                )
            )
        ) AS distance_m
    FROM sensor_coords
    INNER JOIN tickets_geo
        ON ABS(tickets_geo.latitude - sensor_coords.latitude) <= 0.005
       AND ABS(tickets_geo.longitude - sensor_coords.longitude) <= 0.007
),

daily_nearby_311 AS (
    SELECT
        sensor_id,
        ticket_date,
        COUNT(*) AS nearby_311_tickets_on_date,
        SUM(is_catch_basin) AS nearby_311_catch_basin_on_date
    FROM nearby_pairs
    WHERE distance_m <= 500.0
    GROUP BY sensor_id, ticket_date
),

calendar_bounds AS (
    SELECT
        MIN(obs_date) - 90 AS min_feature_date,
        MAX(obs_date) AS max_feature_date
    FROM obs_window
),

feature_calendar AS (
    SELECT generated.obs_date::DATE AS obs_date
    FROM calendar_bounds
    CROSS JOIN generate_series(
        calendar_bounds.min_feature_date,
        calendar_bounds.max_feature_date,
        INTERVAL '1 day'
    ) AS generated(obs_date)
    WHERE calendar_bounds.min_feature_date IS NOT NULL
),

sensor_daily_311 AS (
    SELECT
        sensor_coords.sensor_id,
        feature_calendar.obs_date,
        COALESCE(daily_nearby_311.nearby_311_tickets_on_date, 0) AS nearby_311_tickets_on_date,
        COALESCE(daily_nearby_311.nearby_311_catch_basin_on_date, 0) AS nearby_311_catch_basin_on_date
    FROM sensor_coords
    CROSS JOIN feature_calendar
    LEFT JOIN daily_nearby_311
        ON sensor_coords.sensor_id = daily_nearby_311.sensor_id
       AND feature_calendar.obs_date = daily_nearby_311.ticket_date
),

expected_windows AS (
    SELECT
        sensor_id,
        obs_date,
        COALESCE(
            SUM(nearby_311_tickets_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS expected_7d,
        COALESCE(
            SUM(nearby_311_tickets_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS expected_30d,
        COALESCE(
            SUM(nearby_311_tickets_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 90 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS expected_90d,
        COALESCE(
            SUM(nearby_311_catch_basin_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS expected_catch_30d,
        nearby_311_tickets_on_date AS same_day_tickets
    FROM sensor_daily_311
),

window_mismatch AS (
    SELECT
        'same_day_or_future_311_leakage'::TEXT AS leak_reason,
        features.nearby_311_tickets_500m_7d AS mart_rows,
        expected_windows.expected_7d AS spine_rows
    FROM {{ ref('mart_ml_flood_features') }} AS features
    LEFT JOIN expected_windows
        ON features.sensor_id = expected_windows.sensor_id
       AND features.obs_date = expected_windows.obs_date
    WHERE features.nearby_311_tickets_500m_7d <> COALESCE(expected_windows.expected_7d, 0)
       OR features.nearby_311_tickets_500m_30d <> COALESCE(expected_windows.expected_30d, 0)
       OR features.nearby_311_tickets_500m_90d <> COALESCE(expected_windows.expected_90d, 0)
       OR features.nearby_311_catch_basin_500m_30d <> COALESCE(expected_windows.expected_catch_30d, 0)
)

SELECT leak_reason, mart_rows, spine_rows
FROM row_count_mismatch
UNION ALL
SELECT leak_reason, mart_rows, spine_rows
FROM window_mismatch
