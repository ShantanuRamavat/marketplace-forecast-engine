-- Trips that pass the quality rules; every mart reads from here.
select * from {{ ref('stg_trips') }}
where not bad_trip_time and not missing_zone
