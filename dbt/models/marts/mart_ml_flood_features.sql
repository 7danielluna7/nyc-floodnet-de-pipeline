{{ config(materialized='table') }}

WITH flood_bounds AS (
    SELECT
        MIN(flood_start_time)::DATE AS min_obs_date,
        MAX(flood_start_time)::DATE AS max_obs_date
    FROM {{ ref('stg_flood_events') }}
),

weather_dates AS (
    SELECT obs_date
    FROM {{ ref('stg_nyc_daily_weather') }}
),

obs_window AS (
    SELECT weather_dates.obs_date
    FROM weather_dates
    CROSS JOIN flood_bounds
    WHERE flood_bounds.min_obs_date IS NOT NULL
      AND weather_dates.obs_date BETWEEN flood_bounds.min_obs_date AND flood_bounds.max_obs_date

    UNION

    SELECT weather_dates.obs_date
    FROM weather_dates
    CROSS JOIN flood_bounds
    WHERE flood_bounds.min_obs_date IS NULL
),

sensor_first_flood AS (
    SELECT
        sensor_id,
        MIN(flood_start_time)::DATE AS first_flood_date
    FROM {{ ref('fct_flood_events') }}
    GROUP BY sensor_id
),

sensors AS (
    SELECT
        sensors.sensor_id,
        sensors.borough,
        metadata.latitude,
        metadata.longitude,
        metadata.date_deployed,
        first_flood.first_flood_date,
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

sensor_days AS (
    SELECT
        sensors.sensor_id,
        sensors.borough,
        sensors.latitude,
        sensors.longitude,
        sensors.sensor_first_active_date,
        obs_window.obs_date,
        (obs_window.obs_date - sensors.sensor_first_active_date)::INTEGER AS days_sensor_active
    FROM sensors
    CROSS JOIN obs_window
    WHERE sensors.sensor_first_active_date IS NOT NULL
      AND obs_window.obs_date >= sensors.sensor_first_active_date
),

daily_floods AS (
    SELECT
        sensor_id,
        CAST(flood_start_time AS DATE) AS obs_date,
        COUNT(*) AS event_count_on_date,
        MAX(max_depth_inches) AS max_depth_inches,
        SUM(COALESCE(max_depth_inches, 0)) AS depth_sum_inches,
        SUM(COALESCE(drain_time_mins, 0)) AS drain_sum_mins,
        COUNT(*) FILTER (WHERE drain_time_mins IS NOT NULL) AS drain_event_count
    FROM {{ ref('stg_flood_events') }}
    GROUP BY sensor_id, CAST(flood_start_time AS DATE)
),

labeled AS (
    SELECT
        sensor_days.sensor_id,
        sensor_days.obs_date,
        sensor_days.borough,
        sensor_days.latitude,
        sensor_days.longitude,
        sensor_days.sensor_first_active_date,
        sensor_days.days_sensor_active,
        COALESCE(daily_floods.event_count_on_date, 0) AS event_count_on_date,
        CASE
            WHEN COALESCE(daily_floods.event_count_on_date, 0) > 0 THEN 1
            ELSE 0
        END AS did_flood,
        COALESCE(daily_floods.max_depth_inches, 0.0) AS max_depth_inches,
        COALESCE(daily_floods.depth_sum_inches, 0.0) AS depth_sum_inches,
        COALESCE(daily_floods.drain_sum_mins, 0.0) AS drain_sum_mins,
        COALESCE(daily_floods.drain_event_count, 0) AS drain_event_count
    FROM sensor_days
    LEFT JOIN daily_floods
        ON sensor_days.sensor_id = daily_floods.sensor_id
       AND sensor_days.obs_date = daily_floods.obs_date
),

prior_features AS (
    SELECT
        labeled.*,
        COALESCE(
            SUM(event_count_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS prior_flood_count,
        COALESCE(
            SUM(event_count_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 day' PRECEDING
            ),
            0
        ) AS prior_flood_count_30d,
        COALESCE(
            SUM(event_count_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                RANGE BETWEEN INTERVAL '90 days' PRECEDING AND INTERVAL '1 day' PRECEDING
            ),
            0
        ) AS prior_flood_count_90d,
        SUM(depth_sum_inches) OVER (
            PARTITION BY sensor_id
            ORDER BY obs_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
        / NULLIF(
            SUM(event_count_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS prior_avg_max_depth_inches,
        SUM(drain_sum_mins) OVER (
            PARTITION BY sensor_id
            ORDER BY obs_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
        / NULLIF(
            SUM(drain_event_count) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS prior_avg_drain_mins,
        obs_date - MAX(CASE WHEN did_flood = 1 THEN obs_date END) OVER (
            PARTITION BY sensor_id
            ORDER BY obs_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS days_since_last_flood
    FROM labeled
),

borough_311 AS (
    SELECT
        borough,
        temporary_fix_hotspot_count,
        repeat_after_close_180d_count
    FROM {{ ref('mart_borough_flood_vs_311') }}
)

SELECT
    prior_features.sensor_id,
    prior_features.obs_date,
    prior_features.borough,
    prior_features.latitude,
    prior_features.longitude,
    prior_features.sensor_first_active_date,
    prior_features.days_sensor_active,
    EXTRACT(MONTH FROM prior_features.obs_date)::INTEGER AS month,
    EXTRACT(DOY FROM prior_features.obs_date)::INTEGER AS day_of_year,
    CASE
        WHEN EXTRACT(MONTH FROM prior_features.obs_date)::INTEGER BETWEEN 6 AND 11 THEN 1
        ELSE 0
    END AS is_hurricane_season,
    COALESCE(borough_311.temporary_fix_hotspot_count, 0) AS temporary_fix_hotspot_count,
    COALESCE(borough_311.repeat_after_close_180d_count, 0) AS repeat_after_close_180d_count,
    weather.precipitation_sum_mm,
    weather.rain_sum_mm,
    weather.precipitation_hours,
    weather.wind_speed_10m_max,
    weather.rain_3d_sum,
    weather.rain_7d_sum,
    tides.max_tide_ft,
    tides.tide_range_ft,
    prior_features.prior_flood_count,
    prior_features.prior_flood_count_30d,
    prior_features.prior_flood_count_90d,
    ROUND(
        (
            prior_features.prior_flood_count * 365.0
            / GREATEST(prior_features.days_sensor_active, 30)
        )::NUMERIC,
        4
    )::DOUBLE PRECISION AS prior_flood_rate_per_year,
    ROUND((prior_features.prior_flood_count_30d / 30.0)::NUMERIC, 4)::DOUBLE PRECISION
        AS prior_flood_rate_30d,
    ROUND((prior_features.prior_flood_count_90d / 90.0)::NUMERIC, 4)::DOUBLE PRECISION
        AS prior_flood_rate_90d,
    prior_features.prior_avg_max_depth_inches,
    prior_features.prior_avg_drain_mins,
    prior_features.days_since_last_flood,
    prior_features.did_flood,
    prior_features.event_count_on_date,
    prior_features.max_depth_inches
FROM prior_features
LEFT JOIN {{ ref('stg_nyc_daily_weather') }} AS weather
    ON prior_features.obs_date = weather.obs_date
LEFT JOIN {{ ref('stg_nyc_daily_tides') }} AS tides
    ON prior_features.obs_date = tides.obs_date
LEFT JOIN borough_311
    ON prior_features.borough = borough_311.borough
