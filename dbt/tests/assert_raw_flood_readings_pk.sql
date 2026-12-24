-- Composite primary key uniqueness for raw.flood_readings.
SELECT
    event_id,
    reading_offset_secs
FROM {{ source('raw', 'flood_readings') }}
GROUP BY event_id, reading_offset_secs
HAVING COUNT(*) > 1
