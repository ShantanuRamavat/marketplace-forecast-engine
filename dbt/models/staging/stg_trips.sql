-- One row per completed high-volume FHV trip in the study window, with quality flags.
-- These are completed trips: requests that went unfilled are not in the data, so
-- everything downstream measures served demand.
with raw as (
  select
    hvfhs_license_num,
    {{ source_file_col() }}                         as source_file,
    cast(request_datetime as timestamp)             as request_ts,
    cast(pickup_datetime as timestamp)              as pickup_ts,
    cast(dropoff_datetime as timestamp)             as dropoff_ts,
    cast(PULocationID as integer)                   as pu_zone,
    cast(DOLocationID as integer)                   as do_zone,
    cast(trip_miles as {{ float64() }})                      as trip_miles,
    cast(trip_time as {{ float64() }})                       as trip_seconds,
    cast(base_passenger_fare as {{ float64() }})             as base_passenger_fare,
    cast(driver_pay as {{ float64() }})                      as driver_pay,
    coalesce(cast(cbd_congestion_fee as {{ float64() }}), 0) as cbd_congestion_fee
  from {{ raw_trips() }}
)
select
  raw.*,
  case when hvfhs_license_num = 'HV0003' then 'uber'
       when hvfhs_license_num = 'HV0005' then 'lyft' else 'other' end as company,
  (trip_seconds is null or trip_seconds <= 0 or trip_seconds > 6 * 3600
     or trip_miles is null or trip_miles < 0 or trip_miles > 200
     or (trip_miles > 0.5 and trip_miles / nullif(trip_seconds, 0) * 3600 > 90)) as bad_trip_time,
  (pu_zone is null or do_zone is null or pu_zone not between 1 and 263
     or do_zone not between 1 and 265)                                          as missing_zone
from raw
where request_ts >= timestamp '{{ var("window_start") }}'
  and request_ts <  timestamp '{{ var("window_end") }}'
