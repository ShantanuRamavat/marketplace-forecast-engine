-- Every expected month must be present with a plausible volume, and almost all of
-- a file's rows must belong to its own month. A late or partial file fails here.
with files as (select * from {{ ref('qa_trip_quality') }}),
summary as (
  select count(*) as n_files, min(n_rows) as min_rows,
         max(n_out_of_month * 1.0 / n_rows) as worst_out_of_month
  from files
)
select * from summary
where n_files <> {{ var('expected_months') }}
   or min_rows < 5000000
   or worst_out_of_month > 0.01
