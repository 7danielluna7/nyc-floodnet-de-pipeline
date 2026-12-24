-- Depths, durations, and drainage times must never be negative.
SELECT
    'fct_flood_events' AS model_name,
    event_id AS row_key,
    'negative_event_measure' AS failure_reason
FROM {{ ref('fct_flood_events') }}
WHERE COALESCE(max_depth_inches, 0) < 0
   OR COALESCE(onset_time_mins, 0) < 0
   OR COALESCE(drain_time_mins, 0) < 0
   OR COALESCE(duration_mins, 0) < 0
   OR COALESCE(duration_above_4_inches_mins, 0) < 0
   OR COALESCE(duration_above_12_inches_mins, 0) < 0
   OR COALESCE(duration_above_24_inches_mins, 0) < 0
   OR COALESCE(reading_count, 0) < 0

UNION ALL

SELECT
    'fct_flood_readings' AS model_name,
    reading_key AS row_key,
    'negative_reading_depth' AS failure_reason
FROM {{ ref('fct_flood_readings') }}
WHERE depth_inches < 0
   OR reading_offset_secs < 0

UNION ALL

SELECT
    'stg_flood_events' AS model_name,
    event_id AS row_key,
    'negative_staging_measure' AS failure_reason
FROM {{ ref('stg_flood_events') }}
WHERE COALESCE(max_depth_inches, 0) < 0
   OR COALESCE(duration_mins, 0) < 0
   OR COALESCE(drain_time_mins, 0) < 0
