-- Driver pay per mile and per minute by pickup zone, hour of day and month.
-- Rolled up from the zone-hour mart, so it needs no second scan of the raw trips.
{{ config(materialized='table') }}
select
  zone_id,
  {{ dbt.date_trunc('month', 'hour_ts') }}                  as month,
  cast(extract(hour from hour_ts) as integer)               as hour_of_day,
  sum(trips)                                                as n_trips,
  sum(driver_pay)                                           as driver_pay,
  sum(trip_miles)                                           as trip_miles,
  sum(trip_minutes)                                         as trip_minutes,
  {{ safe_div('sum(driver_pay)', 'sum(trip_miles)') }}      as pay_per_mile,
  {{ safe_div('sum(driver_pay)', 'sum(trip_minutes)') }}    as pay_per_minute,
  {{ safe_div('sum(driver_pay)', 'sum(passenger_fare)') }}  as pay_share_of_fare
from {{ ref('fct_zone_hour_demand') }}
where trips > 0
group by 1, 2, 3
