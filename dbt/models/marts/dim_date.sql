{{ config(materialized='table') }}

WITH event_bounds AS (
    SELECT
        MIN(event_date) AS min_event_date,
        MAX(event_date) AS max_event_date
    FROM {{ ref('stg_flood_events') }}
),

reading_bounds AS (
    SELECT
        MIN(CAST(reading_time AS DATE)) AS min_reading_date,
        MAX(CAST(reading_time AS DATE)) AS max_reading_date
    FROM {{ ref('stg_flood_readings') }}
),

bounds AS (
    SELECT
        COALESCE(
            LEAST(event_bounds.min_event_date, reading_bounds.min_reading_date),
            event_bounds.min_event_date,
            reading_bounds.min_reading_date,
            CURRENT_DATE
        ) AS min_date,
        COALESCE(
            GREATEST(event_bounds.max_event_date, reading_bounds.max_reading_date),
            event_bounds.max_event_date,
            reading_bounds.max_reading_date,
            CURRENT_DATE
        ) AS max_date
    FROM event_bounds
    CROSS JOIN reading_bounds
),

calendar AS (
    SELECT CAST(day_series AS DATE) AS date_day
    FROM bounds
    CROSS JOIN LATERAL generate_series(
        bounds.min_date::TIMESTAMP,
        bounds.max_date::TIMESTAMP,
        INTERVAL '1 day'
    ) AS day_series
)

SELECT
    CAST(TO_CHAR(date_day, 'YYYYMMDD') AS INTEGER) AS date_key,
    date_day,
    EXTRACT(YEAR FROM date_day)::INTEGER AS year,
    EXTRACT(QUARTER FROM date_day)::INTEGER AS quarter,
    EXTRACT(MONTH FROM date_day)::INTEGER AS month,
    TRIM(TO_CHAR(date_day, 'Month')) AS month_name,
    EXTRACT(ISODOW FROM date_day)::INTEGER AS day_of_week,
    TRIM(TO_CHAR(date_day, 'Day')) AS day_name,
    EXTRACT(ISODOW FROM date_day)::INTEGER IN (6, 7) AS is_weekend,
    CASE
        WHEN EXTRACT(MONTH FROM date_day)::INTEGER IN (12, 1, 2) THEN 'Winter'
        WHEN EXTRACT(MONTH FROM date_day)::INTEGER IN (3, 4, 5) THEN 'Spring'
        WHEN EXTRACT(MONTH FROM date_day)::INTEGER IN (6, 7, 8) THEN 'Summer'
        ELSE 'Fall'
    END AS season
FROM calendar
