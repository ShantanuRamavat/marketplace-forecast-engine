{# Body of fct_zone_pair_travel for the pickup zones matching `where`. #}
{% macro pair_travel_sql(relation, where) %}
select
  pu_zone,
  do_zone,
  cast(extract(hour from request_ts) as integer)  as hour_of_day,
  count(*)                                        as n_trips,
  {{ median('trip_miles') }}                      as median_miles,
  {{ median('trip_seconds / 60.0') }}             as median_minutes,
  avg(trip_miles)                                 as mean_miles,
  avg(trip_seconds / 60.0)                        as mean_minutes
from {{ relation }}
where request_ts >= timestamp '{{ var("feature_table_start") }}'
  and request_ts < timestamp '{{ var("feature_table_end") }}'
  and {{ where }}
group by 1, 2, 3
having count(*) >= 5
{% endmacro %}
