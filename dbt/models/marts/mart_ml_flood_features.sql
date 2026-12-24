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

nearby_within_500m AS (
    SELECT
        sensor_id,
        ticket_date,
        unique_key,
        is_catch_basin
    FROM nearby_pairs
    WHERE distance_m <= 500.0
),

daily_nearby_311 AS (
    SELECT
        sensor_id,
        ticket_date,
        COUNT(*) AS nearby_311_tickets_on_date,
        SUM(is_catch_basin) AS nearby_311_catch_basin_on_date
    FROM nearby_within_500m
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

nearby_311_windows AS (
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
        ) AS nearby_311_tickets_500m_7d,
        COALESCE(
            SUM(nearby_311_tickets_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS nearby_311_tickets_500m_30d,
        COALESCE(
            SUM(nearby_311_tickets_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 90 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS nearby_311_tickets_500m_90d,
        COALESCE(
            SUM(nearby_311_catch_basin_on_date) OVER (
                PARTITION BY sensor_id
                ORDER BY obs_date
                ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS nearby_311_catch_basin_500m_30d
    FROM sensor_daily_311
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
    COALESCE(nearby_311_windows.nearby_311_tickets_500m_7d, 0) AS nearby_311_tickets_500m_7d,
    COALESCE(nearby_311_windows.nearby_311_tickets_500m_30d, 0) AS nearby_311_tickets_500m_30d,
    COALESCE(nearby_311_windows.nearby_311_tickets_500m_90d, 0) AS nearby_311_tickets_500m_90d,
    COALESCE(nearby_311_windows.nearby_311_catch_basin_500m_30d, 0) AS nearby_311_catch_basin_500m_30d,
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
LEFT JOIN nearby_311_windows
    ON prior_features.sensor_id = nearby_311_windows.sensor_id
   AND prior_features.obs_date = nearby_311_windows.obs_date
