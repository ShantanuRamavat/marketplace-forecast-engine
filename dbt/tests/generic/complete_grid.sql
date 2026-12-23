{# The zone x time grid has every combination: zero-filled, no missing rows. #}
{% test complete_grid(model, zone_col, time_col) %}
select n_rows, n_zones, n_times
from (
  select count(*) as n_rows, count(distinct {{ zone_col }}) as n_zones,
         count(distinct {{ time_col }}) as n_times
  from {{ model }}
) t
where n_rows <> n_zones * n_times
{% endtest %}
