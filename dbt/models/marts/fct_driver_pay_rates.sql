-- Driver pay per mile and per minute by pickup zone, hour of day and month.
{{ config(materialized='table') }}
select
  pu_zone                                                       as zone_id,
  {{ dbt.date_trunc('month', 'request_ts') }}                   as month,
  cast({{ dbt.date_part('hour', 'request_ts') }} as integer)    as hour_of_day,
  count(*)                                                      as n_trips,
  sum(driver_pay)                                               as driver_pay,
  sum(trip_miles)                                               as trip_miles,
  sum(trip_seconds) / 60.0                                      as trip_minutes,
  {{ safe_div('sum(driver_pay)', 'sum(trip_miles)') }}           as pay_per_mile,
  {{ safe_div('sum(driver_pay)', 'sum(trip_seconds) / 60.0') }}  as pay_per_minute,
  {{ safe_div('sum(driver_pay)', 'sum(base_passenger_fare)') }}  as pay_share_of_fare
from {{ ref('stg_trips_clean') }}
group by 1, 2, 3
