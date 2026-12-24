-- Nearby 311 rolling features must be present and non-negative.
SELECT
    sensor_id,
    obs_date,
    nearby_311_tickets_500m_7d,
    nearby_311_tickets_500m_30d,
    nearby_311_tickets_500m_90d,
    nearby_311_catch_basin_500m_30d
FROM {{ ref('mart_ml_flood_features') }}
WHERE nearby_311_tickets_500m_7d IS NULL
   OR nearby_311_tickets_500m_30d IS NULL
   OR nearby_311_tickets_500m_90d IS NULL
   OR nearby_311_catch_basin_500m_30d IS NULL
   OR nearby_311_tickets_500m_7d < 0
   OR nearby_311_tickets_500m_30d < 0
   OR nearby_311_tickets_500m_90d < 0
   OR nearby_311_catch_basin_500m_30d < 0
   OR nearby_311_tickets_500m_7d > nearby_311_tickets_500m_30d
   OR nearby_311_tickets_500m_30d > nearby_311_tickets_500m_90d
   OR nearby_311_catch_basin_500m_30d > nearby_311_tickets_500m_30d
