{{ config(materialized='view') }}

WITH source_weather AS (
    SELECT
        obs_date,
        precipitation_sum_mm,
        rain_sum_mm,
        precipitation_hours,
        wind_speed_10m_max,
        temperature_2m_mean_c,
        ingested_at
    FROM {{ source('raw', 'nyc_daily_weather') }}
    WHERE obs_date IS NOT NULL
),

cleaned AS (
    SELECT
        obs_date,
        GREATEST(COALESCE(precipitation_sum_mm, 0), 0) AS precipitation_sum_mm,
        GREATEST(COALESCE(rain_sum_mm, 0), 0) AS rain_sum_mm,
        GREATEST(COALESCE(precipitation_hours, 0), 0) AS precipitation_hours,
        wind_speed_10m_max,
        temperature_2m_mean_c,
        ingested_at
    FROM source_weather
)

SELECT
    obs_date,
    precipitation_sum_mm,
    rain_sum_mm,
    precipitation_hours,
    wind_speed_10m_max,
    temperature_2m_mean_c,
    COALESCE(
        SUM(precipitation_sum_mm) OVER (
            ORDER BY obs_date
            ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
        ),
        0
    ) AS rain_3d_sum,
    COALESCE(
        SUM(precipitation_sum_mm) OVER (
            ORDER BY obs_date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ),
        0
    ) AS rain_7d_sum,
    ingested_at
FROM cleaned
