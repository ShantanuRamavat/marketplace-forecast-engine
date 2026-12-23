"""Download raw inputs: TLC high-volume FHV trips, taxi zones, weather, events.

Everything lands under data/raw. Downloads are resumable: a file already
present with the expected size is skipped.

    python -m mfe.data.download all
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import zipfile
from datetime import date, timedelta

import pandas as pd
import requests

from mfe.config import (EVENTS_URL, NYC_LAT, NYC_LON, RAW, SETTINGS, TLC_BASE, WEATHER_URL,
                        ZONE_LOOKUP_URL, ZONES_URL)

TRIPS_DIR = RAW / "fhvhv"
ZONES_DIR = RAW / "zones"
WEATHER_DIR = RAW / "weather"
EVENTS_DIR = RAW / "events"

# Large events only: these close whole streets and draw crowds.
LARGE_EVENT_TYPES = ("Parade", "Street Festival", "Athletic Race / Tour")
LARGE_STREET_EVENT_CLOSURE = "Full Street Closure"


def _fetch(url: str, dest, chunk: int = 1 << 22) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, timeout=60)
    if head.status_code != 200:
        return f"missing {url} ({head.status_code})"
    size = int(head.headers.get("Content-Length", 0))
    if dest.exists() and dest.stat().st_size == size:
        return f"skip {dest.name}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
    tmp.replace(dest)
    return f"ok {dest.name} ({size / 1e6:.0f} MB)"


def download_trips(months: list[str] | None = None, workers: int = 4) -> None:
    months = months or SETTINGS.window.months()
    jobs = {m: TRIPS_DIR / f"fhvhv_tripdata_{m}.parquet" for m in months}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_fetch, f"{TLC_BASE}/{p.name}", p): m for m, p in jobs.items()}
        for fut in cf.as_completed(futs):
            print(fut.result(), flush=True)


def download_zones() -> None:
    z = ZONES_DIR / "taxi_zones.zip"
    print(_fetch(ZONES_URL, z))
    with zipfile.ZipFile(z) as zf:
        zf.extractall(ZONES_DIR)
    print(_fetch(ZONE_LOOKUP_URL, ZONES_DIR / "taxi_zone_lookup.csv"))


def _month_bounds() -> tuple[date, date]:
    w = SETTINGS.window
    start = date.fromisoformat(w.first_month + "-01")
    ly, lm = map(int, w.last_month.split("-"))
    end = (date(ly + (lm == 12), lm % 12 + 1, 1) - timedelta(days=1))
    return start, end


def download_weather() -> None:
    """Hourly weather, two versions.

    * actual: ERA5-based reanalysis (what happened).
    * forecast: Open-Meteo historical-forecast archive, stitched from the
      first hours of each model run. Features use this one, because it is
      close to what was known at prediction time.
    """
    start, end = _month_bounds()
    hourly = "temperature_2m,precipitation,rain,snowfall,wind_speed_10m"
    sources = {
        "actual": WEATHER_URL,
        "forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    }
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in sources.items():
        frames = []
        cur = start
        while cur <= end:
            stop = min(end, date(cur.year + 1, 1, 1) - timedelta(days=1))
            params = dict(latitude=NYC_LAT, longitude=NYC_LON, start_date=cur.isoformat(),
                          end_date=stop.isoformat(), hourly=hourly, timezone="America/New_York")
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            frames.append(pd.DataFrame(r.json()["hourly"]))
            cur = stop + timedelta(days=1)
        df = pd.concat(frames, ignore_index=True)
        df["time"] = pd.to_datetime(df["time"])
        df.to_parquet(WEATHER_DIR / f"weather_{name}.parquet", index=False)
        print(f"ok weather_{name}: {len(df)} hours")


def download_events() -> None:
    """Large permitted events from NYC Open Data (historical permits)."""
    start, end = _month_bounds()
    url = EVENTS_URL.replace("tvpp-9vvx", "bkfu-528j")
    types = ",".join(f"'{t}'" for t in LARGE_EVENT_TYPES)
    where = (f"start_date_time between '{start}T00:00:00' and '{end}T23:59:59' and "
             f"(event_type in ({types}) or (event_type='Street Event' and "
             f"street_closure_type='{LARGE_STREET_EVENT_CLOSURE}'))")
    rows, offset = [], 0
    while True:
        r = requests.get(url, params={"$where": where, "$limit": 50000, "$offset": offset},
                         timeout=120)
        r.raise_for_status()
        batch = r.json()
        rows += batch
        if len(batch) < 50000:
            break
        offset += 50000
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(EVENTS_DIR / "large_events.parquet", index=False)
    (EVENTS_DIR / "query.json").write_text(json.dumps({"url": url, "where": where}, indent=2))
    print(f"ok events: {len(df)} large events")


def _socrata_all(url: str, select: str, where: str | None = None, page: int = 50000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {"$select": select, "$limit": page, "$offset": offset, "$order": ":id"}
        if where:
            params["$where"] = where
        r = requests.get(url, params=params, timeout=300)
        r.raise_for_status()
        batch = r.json()
        rows += batch
        if len(batch) < page:
            return pd.DataFrame(rows)
        offset += page


def download_context() -> None:
    """Zone covariates for the cold-start model: land use (PLUTO) and subway stations."""
    ctx = RAW / "context"
    ctx.mkdir(parents=True, exist_ok=True)
    pluto = _socrata_all(
        "https://data.cityofnewyork.us/resource/64uk-42ks.json",
        "latitude,longitude,landuse,bldgarea,resarea,comarea,officearea,retailarea,unitsres",
        "latitude IS NOT NULL")
    pluto.to_parquet(ctx / "pluto_lots.parquet", index=False)
    print(f"ok pluto: {len(pluto)} tax lots")
    subway = _socrata_all("https://data.ny.gov/resource/39hk-dx4f.json",
                          "station_id,stop_name,borough,gtfs_latitude,gtfs_longitude,daytime_routes")
    subway.to_parquet(ctx / "subway_stations.parquet", index=False)
    print(f"ok subway: {len(subway)} stations")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "trips", "zones", "weather", "events", "context"])
    ap.add_argument("--months", nargs="*")
    a = ap.parse_args()
    if a.what in ("all", "zones"):
        download_zones()
    if a.what in ("all", "weather"):
        download_weather()
    if a.what in ("all", "events"):
        download_events()
    if a.what in ("all", "context"):
        download_context()
    if a.what in ("all", "trips"):
        download_trips(a.months)


if __name__ == "__main__":
    main()
