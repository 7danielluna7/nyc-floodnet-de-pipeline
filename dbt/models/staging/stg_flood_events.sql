{{ config(materialized='view') }}

WITH source_events AS (
    SELECT
        event_id,
        sensor_name,
        sensor_id,
        flood_start_time,
        flood_end_time,
        max_depth_inches,
        onset_time_mins,
        drain_time_mins,
        duration_mins,
        duration_above_4_inches_mins,
        duration_above_12_inches_mins,
        duration_above_24_inches_mins,
        ingested_at,
        UPPER(
            TRIM(
                SPLIT_PART(
                    COALESCE(NULLIF(TRIM(sensor_id), ''), NULLIF(TRIM(sensor_name), ''), ''),
                    '-',
                    1
                )
            )
        ) AS sensor_id_prefix,
        UPPER(
            TRIM(
                SPLIT_PART(
                    COALESCE(NULLIF(TRIM(sensor_name), ''), NULLIF(TRIM(sensor_id), ''), ''),
                    '-',
                    1
                )
            )
        ) AS sensor_name_prefix
    FROM {{ source('raw', 'flood_events') }}
),

parsed AS (
    SELECT
        source_events.*,
        CASE
            WHEN sensor_id_prefix IN ('BK', 'B') OR sensor_name_prefix IN ('BK', 'B') THEN 'Brooklyn'
            WHEN sensor_id_prefix IN ('Q') OR sensor_name_prefix IN ('Q') THEN 'Queens'
            WHEN sensor_id_prefix IN ('MN', 'M') OR sensor_name_prefix IN ('MN', 'M') THEN 'Manhattan'
            WHEN sensor_id_prefix IN ('BX') OR sensor_name_prefix IN ('BX') THEN 'Bronx'
            WHEN sensor_id_prefix IN ('SI') OR sensor_name_prefix IN ('SI') THEN 'Staten Island'
            ELSE 'Unknown'
        END AS borough
    FROM source_events
)

SELECT
    event_id,
    sensor_name,
    sensor_id,
    borough,
    flood_start_time,
    flood_end_time,
    CAST(flood_start_time AS DATE) AS event_date,
    CAST(TO_CHAR(flood_start_time, 'YYYYMMDD') AS INTEGER) AS date_key,
    max_depth_inches,
    onset_time_mins,
    drain_time_mins,
    duration_mins,
    duration_above_4_inches_mins,
    duration_above_12_inches_mins,
    duration_above_24_inches_mins,
    drain_time_mins / NULLIF(onset_time_mins, 0) AS drain_to_onset_ratio,
    drain_time_mins / NULLIF(max_depth_inches, 0) AS drain_mins_per_inch,
    ingested_at
FROM parsed
