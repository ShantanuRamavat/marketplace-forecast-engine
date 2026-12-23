-- Zone x hour served demand. Hours with no trips are filled with zero:
-- dropping them would bias every forecast upward.
{{ config(materialized='table') }}
with spine as (
  select z.zone_id, h.hour_ts
  from {{ ref('dim_zones') }} z
  cross join ({{ hour_spine(var('window_start'), var('window_end')) }}) h
),
agg as (
  select
    pu_zone                                          as zone_id,
    {{ dbt.date_trunc('hour', 'request_ts') }}       as hour_ts,
    count(*)                                         as trips,
    sum(case when company = 'uber' then 1 else 0 end) as uber_trips,
    sum(case when company = 'lyft' then 1 else 0 end) as lyft_trips,
    sum(driver_pay)                                  as driver_pay,
    sum(base_passenger_fare)                         as passenger_fare,
    sum(trip_miles)                                  as trip_miles,
    sum(trip_seconds) / 60.0                         as trip_minutes,
    sum(case when cbd_congestion_fee > 0 then 1 else 0 end) as cbd_fee_trips
  from {{ ref('stg_trips_clean') }}
  group by 1, 2
)
select
  s.zone_id,
  s.hour_ts,
  coalesce(a.trips, 0)          as trips,
  coalesce(a.uber_trips, 0)     as uber_trips,
  coalesce(a.lyft_trips, 0)     as lyft_trips,
  coalesce(a.driver_pay, 0)     as driver_pay,
  coalesce(a.passenger_fare, 0) as passenger_fare,
  coalesce(a.trip_miles, 0)     as trip_miles,
  coalesce(a.trip_minutes, 0)   as trip_minutes,
  coalesce(a.cbd_fee_trips, 0)  as cbd_fee_trips
from spine s
left join agg a using (zone_id, hour_ts)
