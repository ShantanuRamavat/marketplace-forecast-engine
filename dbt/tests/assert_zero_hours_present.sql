-- Zero-filling sanity: small zones must have zero-trip hours, or the spine join broke.
select n_zero
from (select count(*) as n_zero from {{ ref('fct_zone_hour_demand') }} where trips = 0) t
where n_zero = 0
