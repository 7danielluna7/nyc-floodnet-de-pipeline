{{ config(materialized='table') }}

WITH usable_tickets AS (
    SELECT
        unique_key,
        created_date,
        closed_date,
        borough,
        incident_zip,
        incident_address,
        street_name,
        cross_street_1,
        cross_street_2,
        normalized_location_key,
        drainage_category,
        hours_to_close,
        days_since_prev_ticket,
        is_repeat_after_close_30d,
        is_repeat_after_close_90d,
        is_repeat_after_close_180d,
        COALESCE(
            NULLIF(TRIM(incident_address), ''),
            NULLIF(TRIM(street_name), ''),
            NULLIF(
                TRIM(COALESCE(cross_street_1, '') || ' & ' || COALESCE(cross_street_2, '')),
                '&'
            )
        ) AS display_address
    FROM {{ ref('stg_nyc311_drainage') }}
    WHERE normalized_location_key IS NOT NULL
      AND TRIM(SPLIT_PART(normalized_location_key, '|', 1)) <> ''
      AND TRIM(SPLIT_PART(normalized_location_key, '|', 1)) <> '&'
),

location_metrics AS (
    SELECT
        normalized_location_key,
        MAX(display_address) AS sample_address,
        MAX(borough) AS borough,
        MAX(incident_zip) AS incident_zip,
        MODE() WITHIN GROUP (ORDER BY drainage_category) AS primary_category,
        COUNT(*) AS total_tickets,
        COUNT(*) FILTER (WHERE is_repeat_after_close_30d) AS repeat_within_30d,
        COUNT(*) FILTER (WHERE is_repeat_after_close_90d) AS repeat_within_90d,
        COUNT(*) FILTER (WHERE is_repeat_after_close_180d) AS repeat_within_180d,
        COUNT(*) FILTER (WHERE is_repeat_after_close_180d)::NUMERIC
            / NULLIF(COUNT(*) - 1, 0) AS repeat_rate_180d,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY days_since_prev_ticket)
            AS median_days_between_tickets,
        AVG(hours_to_close) AS avg_hours_to_close,
        MIN(created_date) AS first_ticket_at,
        MAX(created_date) AS last_ticket_at
    FROM usable_tickets
    GROUP BY normalized_location_key
    HAVING COUNT(*) >= 2
),

ranked AS (
    SELECT
        location_metrics.*,
        PERCENT_RANK() OVER (ORDER BY repeat_within_180d) AS repeat_count_percentile,
        PERCENT_RANK() OVER (ORDER BY COALESCE(repeat_rate_180d, 0)) AS repeat_rate_percentile,
        PERCENT_RANK() OVER (ORDER BY total_tickets) AS frequency_percentile
    FROM location_metrics
),

scored AS (
    SELECT
        ranked.*,
        ROUND(
            (
                100.0 * (
                    (1.0 / 3.0) * COALESCE(repeat_count_percentile, 0)
                    + (1.0 / 3.0) * COALESCE(repeat_rate_percentile, 0)
                    + (1.0 / 3.0) * COALESCE(frequency_percentile, 0)
                )
            )::NUMERIC,
            2
        ) AS temporary_fix_score
    FROM ranked
)

SELECT
    normalized_location_key,
    sample_address,
    borough,
    incident_zip,
    primary_category,
    total_tickets,
    repeat_within_30d,
    repeat_within_90d,
    repeat_within_180d,
    repeat_rate_180d,
    median_days_between_tickets,
    avg_hours_to_close,
    first_ticket_at,
    last_ticket_at,
    temporary_fix_score,
    DENSE_RANK() OVER (
        ORDER BY temporary_fix_score DESC, total_tickets DESC, normalized_location_key
    ) AS temporary_fix_rank
FROM scored
