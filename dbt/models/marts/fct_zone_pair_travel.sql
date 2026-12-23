-- Typical travel between zone pairs by hour of day, from the three months before
-- feature_table_end only. The pay model and the router use these as
-- "known before the trip" estimates.
-- DuckDB: exact medians hold every value in memory, so the table is filled in eight
-- chunks of pickup zones (post-hooks); in one pass it spills to disk and stalls.
-- BigQuery: one query.
{# Hooks are rendered when they run, so the ref inside them stays literal here. #}
{% set trips = "{{ ref('stg_trips_clean') }}" %}
{% set hooks = [] %}
{% if target.type == 'duckdb' %}
  {% for k in range(8) %}
    {% do hooks.append("insert into {{ this }} " ~ pair_travel_sql(trips, "pu_zone % 8 = " ~ k)) %}
  {% endfor %}
{% endif %}
{{ config(materialized='table', post_hook=hooks) }}
{{ pair_travel_sql(ref('stg_trips_clean'), 'false' if target.type == 'duckdb' else 'true') }}
