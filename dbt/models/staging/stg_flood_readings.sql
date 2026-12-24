{{ config(materialized='view') }}

WITH source_readings AS (
    SELECT
        event_id,
        sensor_id,
        reading_offset_secs,
        reading_time,
        depth_inches,
        ingested_at
    FROM {{ source('raw', 'flood_readings') }}
),

with_deltas AS (
    SELECT
        event_id,
        sensor_id,
        reading_offset_secs,
        reading_time,
        depth_inches,
        ingested_at,
        depth_inches - LAG(depth_inches) OVER (
            PARTITION BY event_id
            ORDER BY reading_offset_secs
        ) AS depth_delta_inches,
        reading_offset_secs - LAG(reading_offset_secs) OVER (
            PARTITION BY event_id
            ORDER BY reading_offset_secs
        ) AS secs_delta
    FROM source_readings
)

SELECT
    event_id || ':' || reading_offset_secs::TEXT AS reading_key,
    event_id,
    sensor_id,
    reading_offset_secs,
    reading_time,
    CAST(TO_CHAR(reading_time, 'YYYYMMDD') AS INTEGER) AS date_key,
    depth_inches,
    depth_delta_inches,
    secs_delta,
    CASE
        WHEN secs_delta > 0 THEN (depth_delta_inches / secs_delta) * 3600.0
        ELSE NULL
    END AS rise_rate_inches_per_hr,
    ingested_at
FROM with_deltas
