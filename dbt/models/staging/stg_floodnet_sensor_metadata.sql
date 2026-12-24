{{ config(materialized='view') }}

SELECT
    sensor_id,
    sensor_name,
    borough,
    latitude,
    longitude,
    tidally_influenced,
    date_deployed,
    ingested_at
FROM {{ source('raw', 'floodnet_sensor_metadata') }}
WHERE sensor_id IS NOT NULL
  AND TRIM(sensor_id) <> ''
