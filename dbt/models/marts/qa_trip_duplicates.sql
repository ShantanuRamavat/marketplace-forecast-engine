-- Exact duplicate rows per monthly source file.
-- DuckDB: one insert per file (post-hooks), so only one month of row hashes is in
-- memory at a time; a single group-by over every file spills tens of GB.
-- BigQuery: one query.
{% set key_cols = "hvfhs_license_num, request_datetime, pickup_datetime, dropoff_datetime, PULocationID, DOLocationID, trip_miles, trip_time, driver_pay" %}
{% set hooks = [] %}
{% if target.type == 'duckdb' %}
  {% for m in study_months() %}
    {% do hooks.append(
      "insert into {{ this }} select 'fhvhv_tripdata_" ~ m ~ ".parquet', coalesce(sum(n - 1), 0) from ("
      ~ "select count(*) as n from read_parquet('" ~ var('raw_trips_dir') ~ "/fhvhv_tripdata_" ~ m ~ ".parquet') "
      ~ "where request_datetime >= timestamp '" ~ var('window_start') ~ "' and request_datetime < timestamp '" ~ var('window_end') ~ "' "
      ~ "group by hash(" ~ key_cols ~ ") having count(*) > 1)") %}
  {% endfor %}
{% endif %}
{{ config(materialized='table', post_hook=hooks) }}
{% if target.type == 'duckdb' %}
select cast(null as varchar) as source_file, cast(0 as bigint) as n_duplicates where false
{% else %}
select source_file, sum(n - 1) as n_duplicates
from (
  select source_file, count(*) as n
  from {{ ref('stg_trips') }}
  group by source_file, hvfhs_license_num, request_ts, pickup_ts, dropoff_ts, pu_zone, do_zone,
           trip_miles, trip_seconds, driver_pay
) d
group by 1
{% endif %}
