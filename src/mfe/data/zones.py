"""Taxi zone geometry: H3 cells, neighbours, congestion-zone flags and covariates.

Trips only carry zone IDs, not coordinates, so every spatial feature comes
from the zone polygons. Outputs (data/processed):

* zones.parquet          one row per zone with borough, area, centroid, CRZ and
                          border flags, land-use mix and subway access
* zone_h3.parquet        zone_id -> H3 cell (resolution 8)
* zone_neighbors.parquet zone_id -> neighbour zone_id (shared boundary)
* zones.geojson          simplified WGS84 polygons for the dashboard

    python -m mfe.data.zones
"""
from __future__ import annotations

import json

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Point, mapping

from mfe.config import H3_RES, PROCESSED, RAW

ZONES_SHP = RAW / "zones" / "taxi_zones" / "taxi_zones.shp"
CTX = RAW / "context"
TIMES_SQ = (40.7580, -73.9855)
# Islands with no street access to the congestion relief zone.
NON_CRZ_MANHATTAN = {103, 104, 105, 202}
# 60th Street, west and east ends: the congestion relief zone's northern edge.
_W60 = (40.7726, -73.9890)
_E60 = (40.7591, -73.9585)


def south_of_60th(lat: float, lon: float) -> bool:
    slope = (_E60[0] - _W60[0]) / (_E60[1] - _W60[1])
    return lat < _W60[0] + (lon - _W60[1]) * slope


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_zone_polygons() -> gpd.GeoDataFrame:
    g = gpd.read_file(ZONES_SHP)
    g["zone_id"] = g["LocationID"].astype(int)
    g = g.dissolve(by="zone_id", aggfunc={"zone": "first", "borough": "first"}).reset_index()
    g["geometry"] = g.geometry.buffer(0)
    return g  # EPSG:2263, feet


def neighbours(g: gpd.GeoDataFrame, k_fallback: int = 2) -> pd.DataFrame:
    buf = g.set_index("zone_id").geometry.buffer(100)  # 100 ft tolerance for slivers
    pairs = gpd.sjoin(gpd.GeoDataFrame(geometry=buf, crs=g.crs).reset_index(),
                      gpd.GeoDataFrame(geometry=buf, crs=g.crs).reset_index(),
                      predicate="intersects")
    pairs = pairs[pairs["zone_id_left"] != pairs["zone_id_right"]]
    out = pairs.rename(columns={"zone_id_left": "zone_id", "zone_id_right": "neighbor_id"})[
        ["zone_id", "neighbor_id"]]
    # Islands get their nearest zones so every zone has spatial context.
    cent = g.set_index("zone_id").geometry.centroid
    lonely = sorted(set(g.zone_id) - set(out.zone_id))
    extra = []
    for z in lonely:
        d = cent.distance(cent[z]).drop(z).nsmallest(k_fallback)
        extra += [(z, int(n)) for n in d.index] + [(int(n), z) for n in d.index]
    if extra:
        out = pd.concat([out, pd.DataFrame(extra, columns=["zone_id", "neighbor_id"])])
    return out.drop_duplicates().sort_values(["zone_id", "neighbor_id"]).reset_index(drop=True)


def h3_cells(g_wgs: gpd.GeoDataFrame, res: int = H3_RES) -> pd.DataFrame:
    rows = []
    for zid, geom in zip(g_wgs.zone_id, g_wgs.geometry):
        cells = set(h3.geo_to_cells(mapping(geom), res))
        if not cells:  # zone smaller than one cell: use the centroid's cell
            c = geom.representative_point()
            cells = {h3.latlng_to_cell(c.y, c.x, res)}
        rows += [(int(zid), c) for c in cells]
    df = pd.DataFrame(rows, columns=["zone_id", "h3"])
    # A cell is owned by one zone only (the first claim wins; centroid fallbacks may overlap).
    return df.drop_duplicates("h3").reset_index(drop=True)


def land_use(g: gpd.GeoDataFrame) -> pd.DataFrame:
    lots = pd.read_parquet(CTX / "pluto_lots.parquet")
    num = ["latitude", "longitude", "bldgarea", "resarea", "comarea", "officearea", "retailarea",
           "unitsres"]
    lots[num] = lots[num].apply(pd.to_numeric, errors="coerce")
    lots = lots.dropna(subset=["latitude", "longitude"])
    pts = gpd.GeoDataFrame(lots, geometry=gpd.points_from_xy(lots.longitude, lots.latitude),
                           crs=4326).to_crs(g.crs)
    j = gpd.sjoin(pts, g[["zone_id", "geometry"]], predicate="within")
    agg = j.groupby("zone_id")[num[2:]].sum()
    agg["n_lots"] = j.groupby("zone_id").size()
    return agg


def subway(g: gpd.GeoDataFrame) -> pd.DataFrame:
    st = pd.read_parquet(CTX / "subway_stations.parquet")
    st[["gtfs_latitude", "gtfs_longitude"]] = st[["gtfs_latitude", "gtfs_longitude"]].astype(float)
    pts = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.gtfs_longitude, st.gtfs_latitude),
                           crs=4326).to_crs(g.crs)
    j = gpd.sjoin(pts, g[["zone_id", "geometry"]], predicate="within")
    cnt = j.groupby("zone_id").size().rename("subway_stations")
    cent = g.set_index("zone_id").geometry.centroid
    nearest_ft = cent.apply(lambda c: pts.distance(c).min())
    return pd.concat([cnt, (nearest_ft * 0.0003048).rename("km_to_subway")], axis=1)


def build() -> pd.DataFrame:
    g = load_zone_polygons()
    g_wgs = g.to_crs(4326)
    cent = g_wgs.geometry.representative_point()

    z = pd.DataFrame({
        "zone_id": g.zone_id.values,
        "zone_name": g.zone.values,
        "borough": g.borough.values,
        "area_km2": (g.geometry.area * 0.09290304e-6).values,
        "lat": cent.y.values,
        "lon": cent.x.values,
    })
    lookup = pd.read_csv(RAW / "zones" / "taxi_zone_lookup.csv").rename(
        columns={"LocationID": "zone_id"})
    z = z.merge(lookup[["zone_id", "service_zone"]], on="zone_id", how="left")
    z["is_airport"] = z.service_zone.isin(["Airports", "EWR"]).astype(int)
    z["km_to_midtown"] = _haversine_km(z.lat, z.lon, *TIMES_SQ)
    z["in_crz"] = [int(b == "Manhattan" and zid not in NON_CRZ_MANHATTAN and south_of_60th(la, lo))
                   for b, zid, la, lo in zip(z.borough, z.zone_id, z.lat, z.lon)]

    nb = neighbours(g)
    crz = set(z.loc[z.in_crz == 1, "zone_id"])
    nb["cross"] = nb.zone_id.isin(crz) != nb.neighbor_id.isin(crz)
    border = set(nb.loc[nb.cross, "zone_id"])
    z["crz_border"] = z.zone_id.isin(border).astype(int)
    z["n_neighbors"] = z.zone_id.map(nb.groupby("zone_id").size()).fillna(0).astype(int)

    lu = land_use(g)
    z = z.merge(lu, left_on="zone_id", right_index=True, how="left")
    sw = subway(g)
    z = z.merge(sw, left_on="zone_id", right_index=True, how="left")
    fill0 = ["bldgarea", "resarea", "comarea", "officearea", "retailarea", "unitsres", "n_lots",
             "subway_stations"]
    z[fill0] = z[fill0].fillna(0)
    tot = z.bldgarea.replace(0, np.nan)
    for c in ("resarea", "comarea", "officearea", "retailarea"):
        z[f"share_{c[:-4]}"] = (z[c] / tot).fillna(0).clip(0, 1)
    z["bldg_density"] = z.bldgarea / z.area_km2 / 1e6  # million sq ft per km2
    z["units_density"] = z.unitsres / z.area_km2 / 1e3
    z["subway_density"] = z.subway_stations / z.area_km2

    cells = h3_cells(g_wgs)
    z["n_h3_cells"] = z.zone_id.map(cells.groupby("zone_id").size()).fillna(0).astype(int)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    z.to_parquet(PROCESSED / "zones.parquet", index=False)
    cells.to_parquet(PROCESSED / "zone_h3.parquet", index=False)
    nb[["zone_id", "neighbor_id"]].to_parquet(PROCESSED / "zone_neighbors.parquet", index=False)

    simp = g_wgs.copy()
    simp["geometry"] = simp.geometry.simplify(0.0002)
    feats = [{"type": "Feature", "properties": {"zone_id": int(r.zone_id), "zone": r.zone,
                                                "borough": r.borough},
              "geometry": mapping(r.geometry)} for r in simp.itertuples()]
    (PROCESSED / "zones.geojson").write_text(json.dumps({"type": "FeatureCollection",
                                                         "features": feats}))
    print(f"zones: {len(z)}  h3 cells: {len(cells)}  neighbour pairs: {len(nb)}  "
          f"CRZ zones: {z.in_crz.sum()}  border zones: {z.crz_border.sum()}")
    return z


def load_zones() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "zones.parquet")


def load_neighbors() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "zone_neighbors.parquet")


if __name__ == "__main__":
    build()
