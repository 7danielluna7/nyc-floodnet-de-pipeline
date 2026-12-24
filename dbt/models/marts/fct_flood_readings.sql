{{
    config(
        materialized='incremental',
        unique_key='reading_key',
        incremental_strategy='delete+insert',
        on_schema_change='sync_all_columns'
    )
}}

SELECT
    reading_key,
    event_id,
    sensor_id,
    date_key,
    reading_offset_secs,
    reading_time,
    depth_inches,
    depth_delta_inches,
    rise_rate_inches_per_hr,
    ingested_at
FROM {{ ref('stg_flood_readings') }}
{% if is_incremental() %}
WHERE ingested_at >= (
    SELECT COALESCE(MAX(ingested_at), '1900-01-01'::timestamptz)
    FROM {{ this }}
)
{% endif %}
