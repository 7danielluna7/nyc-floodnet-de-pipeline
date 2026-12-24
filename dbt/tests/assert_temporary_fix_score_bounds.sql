-- temporary_fix_score must stay on a 0-100 scale and ranks must start at 1.
SELECT
    normalized_location_key,
    temporary_fix_score,
    temporary_fix_rank,
    total_tickets
FROM {{ ref('mart_temporary_fix_hotspots') }}
WHERE temporary_fix_score IS NULL
   OR temporary_fix_score < 0
   OR temporary_fix_score > 100
   OR temporary_fix_rank IS NULL
   OR temporary_fix_rank < 1
   OR total_tickets < 2
