-- Zone x 15-minute served demand for the short-horizon (next two hours) model.
-- Kept to the final twelve months of the window to bound size.
{{ config(materialized='table') }}
{% set start15 = '2025-11-01' %}
with spine as (
  select z.zone_id, q.slot_ts
  from {{ ref('dim_zones') }} z
  cross join ({{ quarter_hour_spine(start15, var('window_end')) }}) q
),
agg as (
  select pu_zone as zone_id, {{ floor_15min('request_ts') }} as slot_ts, count(*) as trips
  from {{ ref('stg_trips_clean') }}
  where request_ts >= timestamp '{{ start15 }}'
  group by 1, 2
)
select s.zone_id, s.slot_ts, coalesce(a.trips, 0) as trips
from spine s left join agg a using (zone_id, slot_ts)
