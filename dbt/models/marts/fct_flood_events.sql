{{
    config(
        materialized='incremental',
        unique_key='event_id',
        incremental_strategy='delete+insert',
        on_schema_change='sync_all_columns'
    )
}}

WITH events AS (
    SELECT *
    FROM {{ ref('stg_flood_events') }}
    {% if is_incremental() %}
    WHERE ingested_at >= (
        SELECT COALESCE(MAX(ingested_at), '1900-01-01'::timestamptz)
        FROM {{ this }}
    )
    {% endif %}
),

reading_stats AS (
    SELECT
        event_id,
        COUNT(*) AS reading_count,
        MAX(rise_rate_inches_per_hr) AS peak_rise_rate_in_per_hr
    FROM {{ ref('stg_flood_readings') }}
    GROUP BY event_id
)

SELECT
    events.event_id,
    events.sensor_id,
    events.date_key,
    events.flood_start_time,
    events.flood_end_time,
    events.max_depth_inches,
    events.onset_time_mins,
    events.drain_time_mins,
    events.duration_mins,
    events.duration_above_4_inches_mins,
    events.duration_above_12_inches_mins,
    events.duration_above_24_inches_mins,
    events.drain_to_onset_ratio,
    events.drain_mins_per_inch,
    COALESCE(reading_stats.reading_count, 0) AS reading_count,
    reading_stats.peak_rise_rate_in_per_hr,
    events.ingested_at
FROM events
LEFT JOIN reading_stats
    ON events.event_id = reading_stats.event_id
