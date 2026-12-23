-- Zero-filling sanity: small zones must have zero-trip hours, or the spine join broke.
select 1 where (select count(*) from {{ ref('fct_zone_hour_demand') }} where trips = 0) = 0
