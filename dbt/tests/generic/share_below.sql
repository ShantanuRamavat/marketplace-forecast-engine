{# Fails when the share of rows matching `condition` exceeds `max_share`. #}
{% test share_below(model, condition, max_share, column_name=None) %}
select bad, total, bad * 1.0 / total as share
from (
  select sum(case when {{ condition }} then 1 else 0 end) as bad, count(*) as total
  from {{ model }}
) t
where bad * 1.0 / total > {{ max_share }}
{% endtest %}
