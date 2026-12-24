{{ config(materialized='table') }}

WITH floodnet_by_borough AS (
    SELECT
        borough,
        COUNT(*) AS floodnet_sensor_count,
        SUM(event_count) AS total_flood_events,
        AVG(vulnerability_score) AS avg_vulnerability_score,
        AVG(avg_drain_time_mins) AS avg_drain_mins
    FROM {{ ref('mart_sensor_vulnerability') }}
    GROUP BY borough
),

tickets_by_borough AS (
    SELECT
        borough,
        COUNT(*) AS total_311_drainage_tickets,
        COUNT(*) FILTER (WHERE is_repeat_after_close_180d) AS repeat_after_close_180d_count
    FROM {{ ref('stg_nyc311_drainage') }}
    GROUP BY borough
),

hotspots_by_borough AS (
    SELECT
        borough,
        COUNT(*) AS temporary_fix_hotspot_count
    FROM {{ ref('mart_temporary_fix_hotspots') }}
    GROUP BY borough
),

boroughs AS (
    SELECT borough FROM floodnet_by_borough
    UNION
    SELECT borough FROM tickets_by_borough
    UNION
    SELECT borough FROM hotspots_by_borough
)

SELECT
    boroughs.borough,
    COALESCE(floodnet_by_borough.floodnet_sensor_count, 0) AS floodnet_sensor_count,
    COALESCE(floodnet_by_borough.total_flood_events, 0) AS total_flood_events,
    floodnet_by_borough.avg_vulnerability_score,
    floodnet_by_borough.avg_drain_mins,
    COALESCE(tickets_by_borough.total_311_drainage_tickets, 0) AS total_311_drainage_tickets,
    COALESCE(tickets_by_borough.repeat_after_close_180d_count, 0) AS repeat_after_close_180d_count,
    COALESCE(hotspots_by_borough.temporary_fix_hotspot_count, 0) AS temporary_fix_hotspot_count
FROM boroughs
LEFT JOIN floodnet_by_borough
    ON boroughs.borough = floodnet_by_borough.borough
LEFT JOIN tickets_by_borough
    ON boroughs.borough = tickets_by_borough.borough
LEFT JOIN hotspots_by_borough
    ON boroughs.borough = hotspots_by_borough.borough
