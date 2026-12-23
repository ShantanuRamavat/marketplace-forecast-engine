-- Taxi zones that can be pickup locations (264/265 are Unknown / Outside NYC).
select
  cast({{ adapter.quote("LocationID") }} as integer) as zone_id,
  {{ adapter.quote("Borough") }}                     as borough,
  {{ adapter.quote("Zone") }}                        as zone_name,
  service_zone
from {{ ref('taxi_zone_lookup') }}
where cast({{ adapter.quote("LocationID") }} as integer) between 1 and 263
