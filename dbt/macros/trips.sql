{# Raw trip relation, dispatched per adapter so one set of models serves both targets. #}
{% macro raw_trips() %}{{ return(adapter.dispatch('raw_trips')()) }}{% endmacro %}

{% macro duckdb__raw_trips() %}
  read_parquet('{{ var("raw_trips_glob") }}', filename = true, union_by_name = true)
{% endmacro %}

{% macro bigquery__raw_trips() %}
  {{ source('tlc', 'fhvhv_trips') }}
{% endmacro %}

{# Source file name: DuckDB exposes it as `filename`; the BigQuery loader writes `source_file`. #}
{% macro source_file_col() %}{{ return(adapter.dispatch('source_file_col')()) }}{% endmacro %}
{% macro duckdb__source_file_col() %}regexp_extract(filename, 'fhvhv_tripdata_[0-9-]+\.parquet'){% endmacro %}
{% macro bigquery__source_file_col() %}source_file{% endmacro %}

{# Every hour in [start, end). #}
{% macro hour_spine(start, end) %}{{ return(adapter.dispatch('hour_spine')(start, end)) }}{% endmacro %}
{% macro duckdb__hour_spine(start, end) %}
  select unnest(generate_series(timestamp '{{ start }}', timestamp '{{ end }}' - interval 1 hour, interval 1 hour)) as hour_ts
{% endmacro %}
{% macro bigquery__hour_spine(start, end) %}
  select hour_ts from unnest(generate_timestamp_array(timestamp '{{ start }}', timestamp_sub(timestamp '{{ end }}', interval 1 hour), interval 1 hour)) as hour_ts
{% endmacro %}

{% macro quarter_hour_spine(start, end) %}{{ return(adapter.dispatch('quarter_hour_spine')(start, end)) }}{% endmacro %}
{% macro duckdb__quarter_hour_spine(start, end) %}
  select unnest(generate_series(timestamp '{{ start }}', timestamp '{{ end }}' - interval 15 minute, interval 15 minute)) as slot_ts
{% endmacro %}
{% macro bigquery__quarter_hour_spine(start, end) %}
  select slot_ts from unnest(generate_timestamp_array(timestamp '{{ start }}', timestamp_sub(timestamp '{{ end }}', interval 15 minute), interval 15 minute)) as slot_ts
{% endmacro %}

{# Truncate a timestamp to its 15-minute slot. #}
{% macro floor_15min(col) %}{{ return(adapter.dispatch('floor_15min')(col)) }}{% endmacro %}
{% macro duckdb__floor_15min(col) %}time_bucket(interval 15 minute, {{ col }}){% endmacro %}
{% macro bigquery__floor_15min(col) %}timestamp_seconds(div(unix_seconds({{ col }}), 900) * 900){% endmacro %}

{% macro median(col) %}{{ return(adapter.dispatch('median')(col)) }}{% endmacro %}
{% macro duckdb__median(col) %}quantile_cont({{ col }}, 0.5){% endmacro %}
{% macro bigquery__median(col) %}approx_quantiles({{ col }}, 100)[offset(50)]{% endmacro %}

{% macro safe_div(a, b) %}case when {{ b }} > 0 then {{ a }} / {{ b }} end{% endmacro %}

{% macro month_str(col) %}{{ return(adapter.dispatch('month_str')(col)) }}{% endmacro %}
{% macro duckdb__month_str(col) %}strftime({{ col }}, '%Y-%m'){% endmacro %}
{% macro bigquery__month_str(col) %}format_timestamp('%Y-%m', {{ col }}){% endmacro %}

{# Months of the study window as 'YYYY-MM' strings. #}
{% macro study_months() %}
  {% set out = [] %}
  {% set y = var('window_start')[:4] | int %}
  {% set m = var('window_start')[5:7] | int %}
  {% for i in range(var('expected_months')) %}
    {% set k = m - 1 + i %}
    {% do out.append("%04d-%02d" | format(y + k // 12, k % 12 + 1)) %}
  {% endfor %}
  {{ return(out) }}
{% endmacro %}

{# 64-bit float: BigQuery has no DOUBLE, and FLOAT is only 32 bits on DuckDB. #}
{% macro float64() %}{{ return(adapter.dispatch('float64')()) }}{% endmacro %}
{% macro duckdb__float64() %}double{% endmacro %}
{% macro bigquery__float64() %}float64{% endmacro %}
