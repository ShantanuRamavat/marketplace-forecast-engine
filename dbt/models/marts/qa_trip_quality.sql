-- One row per monthly source file: volume, duplicates, impossible times, missing
-- zones and how many rows fall outside the file's own month (late or misfiled data).
{{ config(materialized='table') }}
with per_file as (
  select
    source_file,
    count(*)                                                     as n_rows,
    sum(case when bad_trip_time then 1 else 0 end)               as n_bad_time,
    sum(case when missing_zone then 1 else 0 end)                as n_missing_zone,
    min(request_ts)                                              as min_request,
    max(request_ts)                                              as max_request,
    sum(case when {{ month_str('request_ts') }} <> substr(source_file, 16, 7) then 1 else 0 end) as n_out_of_month
  from {{ ref('stg_trips') }}
  group by 1
)
select p.*, coalesce(d.n_duplicates, 0) as n_duplicates
from per_file p left join {{ ref('qa_trip_duplicates') }} d using (source_file)
