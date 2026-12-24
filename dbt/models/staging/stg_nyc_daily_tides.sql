{{ config(materialized='view') }}

SELECT
    obs_date,
    max_tide_ft,
    min_tide_ft,
    COALESCE(
        tide_range_ft,
        max_tide_ft - min_tide_ft
    ) AS tide_range_ft,
    ingested_at
FROM {{ source('raw', 'nyc_daily_tides') }}
WHERE obs_date IS NOT NULL
