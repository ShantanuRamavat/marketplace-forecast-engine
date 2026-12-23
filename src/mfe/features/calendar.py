"""Hourly context known at prediction time: holidays, large events, weather forecast.

* Holidays are fixed in advance.
* Events: NYC permits are issued weeks ahead. The open data has no issue date,
  so we assume an event is known 7 days before it starts and only use
  events whose start is at least 7 days after the forecast origin.
  Origins are at most 24 h before the target, so every event in the target
  window is usable. This assumption is stated in the README.
* Weather comes from the historical-forecast archive, not observations.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from mfe.config import RAW

BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island"]
EVENT_NOTICE_DAYS = 7


def holiday_table(start: str, end: str) -> pd.DataFrame:
    """Daily table: is_holiday (federal + NYC-relevant extras) and named period flags."""
    days = pd.date_range(start, end, freq="D")
    fed = set(USFederalHolidayCalendar().holidays(start, end).normalize())
    extra = set()
    for y in range(days[0].year, days[-1].year + 1):
        extra |= {pd.Timestamp(y, 12, 24), pd.Timestamp(y, 12, 31)}
        # Day after Thanksgiving: fourth Thursday of November + 1.
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="W-THU")
        extra.add(nov[3] + pd.Timedelta(days=1))
    df = pd.DataFrame({"date": days})
    df["is_holiday"] = df.date.isin(fed | extra).astype(int)
    df["is_fed_holiday"] = df.date.isin(fed).astype(int)
    md = df.date.dt.month * 100 + df.date.dt.day
    df["xmas_period"] = ((md >= 1220) | (md <= 102)).astype(int)
    hol_dates = np.array(sorted(fed | extra), dtype="datetime64[ns]")
    d = df.date.values.astype("datetime64[ns]")
    idx = np.searchsorted(hol_dates, d)
    nxt = hol_dates[np.minimum(idx, len(hol_dates) - 1)]
    prv = hol_dates[np.maximum(idx - 1, 0)]
    df["days_to_holiday"] = np.clip((nxt - d).astype("timedelta64[D]").astype(int), 0, 30)
    df["days_from_holiday"] = np.clip((d - prv).astype("timedelta64[D]").astype(int), 0, 30)
    return df


@lru_cache(maxsize=1)
def events_hourly() -> pd.DataFrame:
    """Large-event counts per hour and borough (active events)."""
    ev = pd.read_parquet(RAW / "events" / "large_events.parquet")
    ev["start"] = pd.to_datetime(ev.start_date_time).dt.floor("h")
    ev["end"] = pd.to_datetime(ev.end_date_time).dt.ceil("h")
    ev = ev[(ev.end > ev.start) & (ev.end - ev.start <= pd.Timedelta(hours=18))]
    ev["borough"] = ev.event_borough.fillna("Manhattan")
    rows = []
    for s, e, b in zip(ev.start, ev.end, ev.borough):
        for h in pd.date_range(s, e - pd.Timedelta(hours=1), freq="h"):
            rows.append((h, b))
    out = pd.DataFrame(rows, columns=["hour_ts", "borough"])
    return out.groupby(["hour_ts", "borough"]).size().rename("events").reset_index()


@lru_cache(maxsize=1)
def weather_forecast() -> pd.DataFrame:
    w = pd.read_parquet(RAW / "weather" / "weather_forecast.parquet")
    w = w.rename(columns={"time": "hour_ts", "temperature_2m": "temp_c",
                          "wind_speed_10m": "wind_kmh"})
    w = w.drop_duplicates("hour_ts").set_index("hour_ts").sort_index()
    w = w[["temp_c", "precipitation", "rain", "snowfall", "wind_kmh"]].interpolate(limit=6)
    return w


def hourly_context(hours: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per hour: calendar, holiday, weather forecast and citywide event count."""
    df = pd.DataFrame(index=hours)
    df["hour"] = hours.hour
    df["dow"] = hours.dayofweek
    df["month"] = hours.month
    df["how"] = df.dow * 24 + df.hour  # hour of week
    hol = holiday_table(str(hours.min().date()), str((hours.max() + pd.Timedelta(days=1)).date()))
    hol = hol.set_index("date")
    day = hours.normalize()
    for c in ("is_holiday", "is_fed_holiday", "xmas_period", "days_to_holiday", "days_from_holiday"):
        df[c] = hol[c].reindex(day).values
    w = weather_forecast().reindex(hours).ffill(limit=3)
    df = df.join(w)
    ev = events_hourly().groupby("hour_ts").events.sum().reindex(hours).fillna(0)
    df["events_city"] = ev.values
    return df


def borough_events(hours: pd.DatetimeIndex) -> pd.DataFrame:
    """hours x borough matrix of active large events."""
    ev = events_hourly().pivot(index="hour_ts", columns="borough", values="events")
    return ev.reindex(index=hours, columns=BOROUGHS).fillna(0)
