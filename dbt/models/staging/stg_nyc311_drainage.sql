{{ config(materialized='view') }}

WITH source_tickets AS (
    SELECT
        unique_key,
        created_date,
        closed_date,
        agency,
        complaint_type,
        descriptor,
        borough AS source_borough,
        incident_zip,
        incident_address,
        street_name,
        cross_street_1,
        cross_street_2,
        status,
        resolution_description,
        latitude,
        longitude,
        ingested_at
    FROM {{ source('raw', 'nyc311_drainage_requests') }}
),

normalized AS (
    SELECT
        source_tickets.*,
        CASE UPPER(TRIM(COALESCE(source_borough, '')))
            WHEN 'QUEENS' THEN 'Queens'
            WHEN 'BROOKLYN' THEN 'Brooklyn'
            WHEN 'MANHATTAN' THEN 'Manhattan'
            WHEN 'BRONX' THEN 'Bronx'
            WHEN 'STATEN ISLAND' THEN 'Staten Island'
            ELSE 'Unknown'
        END AS borough,
        UPPER(
            TRIM(
                COALESCE(
                    NULLIF(TRIM(incident_address), ''),
                    NULLIF(TRIM(street_name), ''),
                    COALESCE(TRIM(cross_street_1), '') || ' & ' || COALESCE(TRIM(cross_street_2), '')
                )
            )
        ) || '|' || COALESCE(TRIM(incident_zip), '') AS normalized_location_key,
        CASE
            WHEN descriptor ILIKE '%Catch Basin%' THEN 'catch_basin'
            WHEN descriptor ILIKE '%Sewer Backup%' THEN 'sewer_backup'
            WHEN descriptor ILIKE '%Street Flooding%'
              OR descriptor ILIKE '%Highway Flooding%' THEN 'street_flooding'
            ELSE 'other_drainage'
        END AS drainage_category,
        CASE
            WHEN closed_date IS NOT NULL AND closed_date >= created_date
                THEN EXTRACT(EPOCH FROM (closed_date - created_date)) / 3600.0
            ELSE NULL
        END AS hours_to_close
    FROM source_tickets
),

windowed AS (
    SELECT
        normalized.*,
        LAG(created_date) OVER (
            PARTITION BY normalized_location_key
            ORDER BY created_date, unique_key
        ) AS prev_created_date,
        LAG(closed_date) OVER (
            PARTITION BY normalized_location_key
            ORDER BY created_date, unique_key
        ) AS prev_closed_date
    FROM normalized
)

SELECT
    unique_key,
    created_date,
    closed_date,
    agency,
    complaint_type,
    descriptor,
    borough,
    incident_zip,
    incident_address,
    street_name,
    cross_street_1,
    cross_street_2,
    status,
    resolution_description,
    latitude,
    longitude,
    ingested_at,
    normalized_location_key,
    drainage_category,
    hours_to_close,
    CASE
        WHEN prev_created_date IS NULL THEN NULL
        ELSE EXTRACT(EPOCH FROM (created_date - prev_created_date)) / 86400.0
    END AS days_since_prev_ticket,
    CASE
        WHEN prev_closed_date IS NULL THEN NULL
        ELSE EXTRACT(EPOCH FROM (created_date - prev_closed_date)) / 86400.0
    END AS days_since_prev_close,
    CASE
        WHEN prev_closed_date IS NOT NULL
         AND created_date >= prev_closed_date
         AND created_date <= prev_closed_date + INTERVAL '30 days'
            THEN TRUE
        ELSE FALSE
    END AS is_repeat_after_close_30d,
    CASE
        WHEN prev_closed_date IS NOT NULL
         AND created_date >= prev_closed_date
         AND created_date <= prev_closed_date + INTERVAL '90 days'
            THEN TRUE
        ELSE FALSE
    END AS is_repeat_after_close_90d,
    CASE
        WHEN prev_closed_date IS NOT NULL
         AND created_date >= prev_closed_date
         AND created_date <= prev_closed_date + INTERVAL '180 days'
            THEN TRUE
        ELSE FALSE
    END AS is_repeat_after_close_180d
FROM windowed
