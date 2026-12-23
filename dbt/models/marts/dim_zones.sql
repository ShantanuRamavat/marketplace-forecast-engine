-- Taxi zones that can be pickup locations (264/265 are Unknown / Outside NYC).
select
  cast("LocationID" as integer) as zone_id,
  "Borough"                     as borough,
  "Zone"                        as zone_name,
  service_zone
from {{ ref('taxi_zone_lookup') }}
where cast("LocationID" as integer) between 1 and 263
