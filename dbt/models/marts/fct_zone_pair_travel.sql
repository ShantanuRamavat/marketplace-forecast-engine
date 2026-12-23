-- Typical travel between zone pairs by hour of day, from trips before
-- feature_table_end only. The pay model and the router use these as
-- "known before the trip" estimates of distance and time.
{{ config(materialized='table') }}
select
  pu_zone,
  do_zone,
  cast({{ dbt.date_part('hour', 'request_ts') }} as integer)                     as hour_of_day,
  count(*)                                                                         as n_trips,
  {{ median('trip_miles') }}                                                       as median_miles,
  {{ median('trip_seconds / 60.0') }}                                              as median_minutes,
  avg(trip_miles)                                                                  as mean_miles,
  avg(trip_seconds / 60.0)                                                         as mean_minutes
from {{ ref('stg_trips_clean') }}
where request_ts < timestamp '{{ var("feature_table_end") }}'
group by 1, 2, 3
having count(*) >= 5
