{{ config(materialized='table') }}

WITH ranked AS (
    SELECT
        sensor_id,
        sensor_name,
        borough,
        flood_start_time,
        ROW_NUMBER() OVER (
            PARTITION BY sensor_id
            ORDER BY flood_start_time DESC, event_id DESC
        ) AS recency_rank
    FROM {{ ref('stg_flood_events') }}
)

SELECT
    events.sensor_id,
    latest.sensor_name,
    latest.borough,
    COUNT(*) AS total_events,
    MIN(events.flood_start_time) AS first_flood_at,
    MAX(events.flood_start_time) AS last_flood_at
FROM {{ ref('stg_flood_events') }} AS events
INNER JOIN ranked AS latest
    ON events.sensor_id = latest.sensor_id
   AND latest.recency_rank = 1
GROUP BY
    events.sensor_id,
    latest.sensor_name,
    latest.borough
