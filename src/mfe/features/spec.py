"""Feature definitions, written once and used for training, backtests and serving.

Every feature for a forecast made at origin slot ``t`` for target slot
``tau = t + h`` uses demand at slots <= t only. Calendar, holiday, event and
weather-forecast values at ``tau`` are known in advance and are allowed.
``tests/test_leakage.py`` enforces this by corrupting all demand after ``t``
and checking the features do not change.

The same builder runs at two resolutions:
  hourly   : week = 168 slots, day = 24,  horizons 1..24
  15-minute: week = 672 slots, day = 96,  horizons 1..8 (next two hours)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mfe.features.calendar import BOROUGHS, borough_events, hourly_context

CONTEXT_COLS = ["hour", "dow", "month", "is_holiday", "is_fed_holiday", "xmas_period",
                "days_to_holiday", "days_from_holiday", "temp_c", "precipitation", "snowfall",
                "wind_kmh", "events_city"]
STATIC_COLS = ["borough_code", "is_airport", "in_crz", "log_area"]
DEMAND_COLS = ["lag0", "lag1", "lag2", "mean_day", "mean_week", "seas1", "seas2", "seas3",
               "seas4", "seas_mean", "day_ago", "momentum", "nb_lag0", "nb_seas1", "log_scale"]
FEATURES = ["zone_id", "h"] + DEMAND_COLS + CONTEXT_COLS + STATIC_COLS + ["events_borough"]
CATEGORICAL = ["zone_id", "borough_code"]


@dataclass(frozen=True)
class Resolution:
    name: str
    freq: str
    week: int
    day: int
    horizons: tuple[int, ...]


HOURLY = Resolution("hourly", "h", 168, 24, tuple(range(1, 25)))
QUARTER = Resolution("15min", "15min", 672, 96, tuple(range(1, 9)))


class FeatureBuilder:
    """Precomputes per-slot arrays once, then gathers rows for any (origin, zone, horizon)."""

    def __init__(self, Y: np.ndarray, slots: pd.DatetimeIndex, zones: pd.DataFrame,
                 adjacency: np.ndarray, res: Resolution = HOURLY):
        self.Y = Y.astype(np.float32)
        self.slots = slots
        self.res = res
        self.zones = zones.reset_index(drop=True)
        T, Z = Y.shape
        assert Z == len(zones)
        C = np.vstack([np.zeros((1, Z)), np.cumsum(self.Y, axis=0, dtype=np.float64)])
        self._C = C
        self.scale = self._rolling_mean(4 * res.week) + 0.5  # 4-week mean, floored
        A = adjacency / np.maximum(adjacency.sum(1, keepdims=True), 1)
        self.nbY = (self.Y @ A.T).astype(np.float32)
        self.nb_scale = (self.scale @ A.T).astype(np.float32)
        hours = slots.floor("h")
        ctx = hourly_context(pd.DatetimeIndex(hours.unique()))
        self.ctx = ctx.reindex(hours).reset_index(drop=True)
        if res is QUARTER:  # use the slot's own clock, not just the hour
            self.ctx["hour"] = slots.hour + slots.minute / 60.0
        bev = borough_events(pd.DatetimeIndex(hours.unique())).reindex(hours)
        self.bev = bev.values.astype(np.float32)
        self.zone_borough = np.array([BOROUGHS.index(b) if b in BOROUGHS else 0
                                      for b in self.zones.borough])
        self.static = np.column_stack([
            self.zone_borough, self.zones.is_airport.values, self.zones.in_crz.values,
            np.log(self.zones.area_km2.values + 1e-3)]).astype(np.float32)
        self.min_origin = 4 * res.week + 4 * res.week  # history needed for seas4 + scale

    def _rolling_mean(self, w: int) -> np.ndarray:
        T = self.Y.shape[0]
        idx = np.arange(T)
        lo = np.maximum(idx - w + 1, 0)
        s = self._C[idx + 1] - self._C[lo]
        return (s / (idx + 1 - lo)[:, None]).astype(np.float32)

    def _window_mean(self, t: np.ndarray, z: np.ndarray, w: int) -> np.ndarray:
        lo = np.maximum(t - w + 1, 0)
        return ((self._C[t + 1, z] - self._C[lo, z]) / (t + 1 - lo)).astype(np.float32)

    def rows(self, t: np.ndarray, z: np.ndarray, h: np.ndarray) -> pd.DataFrame:
        """Feature rows for origin slot t, zone index z, horizon h (equal-length arrays)."""
        t, z, h = (np.asarray(a, dtype=np.int64) for a in (t, z, h))
        W, D = self.res.week, self.res.day
        tau = t + h
        Y = self.Y
        sc = self.scale[t, z]
        f = {
            "zone_id": self.zones.zone_id.values[z],
            "h": h,
            "lag0": Y[t, z] / sc,
            "lag1": Y[t - 1, z] / sc,
            "lag2": Y[t - 2, z] / sc,
            "mean_day": self._window_mean(t, z, D) / sc,
            "mean_week": self._window_mean(t, z, W) / sc,
            "seas1": Y[tau - W, z] / sc,
            "seas2": Y[tau - 2 * W, z] / sc,
            "seas3": Y[tau - 3 * W, z] / sc,
            "seas4": Y[tau - 4 * W, z] / sc,
        }
        f["seas_mean"] = (f["seas1"] + f["seas2"] + f["seas3"] + f["seas4"]) / 4
        # tau - D <= t only when h <= D; otherwise fall back to the last full day.
        day_idx = np.where(h <= D, tau - D, tau - 2 * D)
        f["day_ago"] = Y[day_idx, z] / sc
        recent = Y[t, z] + Y[t - 1, z] + Y[t - 2, z]
        lastwk = Y[t - W, z] + Y[t - W - 1, z] + Y[t - W - 2, z]
        f["momentum"] = (recent + 1) / (lastwk + 1)
        f["nb_lag0"] = self.nbY[t, z] / self.nb_scale[t, z]
        f["nb_seas1"] = self.nbY[tau - W, z] / self.nb_scale[t, z]
        f["log_scale"] = np.log(sc)
        df = pd.DataFrame(f)
        ctx = self.ctx.iloc[tau].reset_index(drop=True)
        for c in CONTEXT_COLS:
            df[c] = ctx[c].values
        for j, c in enumerate(STATIC_COLS):
            df[c] = self.static[z, j]
        df["events_borough"] = self.bev[tau, self.zone_borough[z]]
        return df[FEATURES]

    def grid(self, origins: np.ndarray, zone_idx: np.ndarray | None = None,
             horizons: tuple[int, ...] | None = None):
        """All (origin, zone, horizon) combinations. Returns (t, z, h) arrays."""
        zone_idx = np.arange(self.Y.shape[1]) if zone_idx is None else np.asarray(zone_idx)
        horizons = np.asarray(horizons or self.res.horizons)
        t, z, h = np.meshgrid(origins, zone_idx, horizons, indexing="ij")
        return t.ravel(), z.ravel(), h.ravel()

    def sample(self, origins: np.ndarray, zone_idx: np.ndarray, k: int, rng: np.random.Generator):
        """k random horizons per (origin, zone): keeps training sets small and covers all horizons."""
        t, z = np.meshgrid(origins, zone_idx, indexing="ij")
        t, z = np.repeat(t.ravel(), k), np.repeat(z.ravel(), k)
        h = rng.choice(np.asarray(self.res.horizons), size=t.size)
        return t, z, h

    def target(self, t, z, h) -> np.ndarray:
        return self.Y[np.asarray(t) + np.asarray(h), np.asarray(z)]

    def scale_at(self, t, z) -> np.ndarray:
        return self.scale[np.asarray(t), np.asarray(z)]
