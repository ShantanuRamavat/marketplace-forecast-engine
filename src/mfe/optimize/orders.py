"""Synthetic delivery orders on real zones, travel times and pay levels.

Everything about the orders is SYNTHETIC: stores, order volumes, destinations and deadlines.
Real inputs: zone-to-zone miles and minutes by hour (TLC medians, April-June 2026), ride demand
used to spread destinations, and the driver pay formula fitted on July 2026 trips.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from mfe.config import PROCESSED
from mfe.data.tables import load_zones
from mfe.optimize.bundling import Instance, PayRates
from mfe.pay.model import TRAVEL, TravelLookup

# Synthetic stores: one zone in each of six different kinds of neighbourhood.
HUBS = {161: "Midtown Center", 181: "Park Slope", 7: "Astoria", 129: "Jackson Heights",
        61: "Crown Heights North", 235: "University Heights"}
RADIUS_KM = 4.0
OPEN_HOURS = tuple(range(8, 22))      # orders arrive 08:00-22:00
CAPACITY = 4


@lru_cache(maxsize=1)
def fit_pay_rates() -> dict:
    """pay = base + per_mile * miles + per_minute * minutes, OLS on July 2026 trips."""
    d = pd.read_parquet(PROCESSED / "pay_trips_2026-07.parquet",
                        columns=["miles", "minutes", "driver_pay"])
    A = np.column_stack([np.ones(len(d)), d.miles, d.minutes])
    b, *_ = np.linalg.lstsq(A, d.driver_pay.values, rcond=None)
    r2 = 1 - ((d.driver_pay - A @ b) ** 2).sum() / ((d.driver_pay - d.driver_pay.mean()) ** 2).sum()
    return {"base": float(b[0]), "per_mile": float(b[1]), "per_minute": float(b[2]),
            "r2": float(r2), "trips": len(d)}


def pay_rates() -> PayRates:
    f = fit_pay_rates()
    return PayRates(f["base"], f["per_mile"], f["per_minute"])


class Market:
    """One store: its delivery zones, where orders go, and travel matrices per hour."""

    def __init__(self, hub: int, lookup: TravelLookup, zones: pd.DataFrame, weight: pd.Series):
        z = zones[(zones.is_airport == 0) & (zones.borough != "EWR")]
        km = lookup.straight_km(np.full(len(z), hub), z.zone_id.values)
        z = z[km <= RADIUS_KM]
        self.hub = hub
        self.zones = z.zone_id.values
        w = weight.reindex(self.zones).fillna(0).values + 1e-6
        self.prob = w / w.sum()
        nodes = np.r_[hub, self.zones]                 # node 0 is the store
        n = len(nodes)
        a, b = (x.ravel() for x in np.meshgrid(nodes, nodes, indexing="ij"))
        self.miles, self.minutes = {}, {}
        for h in range(24):
            e = lookup(a, b, np.full(len(a), h))
            self.miles[h] = e.exp_miles.values.reshape(n, n)
            self.minutes[h] = e.exp_minutes.values.reshape(n, n)

    def instance(self, dest: np.ndarray, deadline: np.ndarray, hour: int, rates: PayRates,
                 traffic: float = 1.0, capacity: int = CAPACITY) -> Instance:
        """``dest`` holds node numbers (1-based positions in ``zones``)."""
        ix = np.r_[0, dest]
        sub = np.ix_(ix, ix)
        return Instance(self.miles[hour][sub], self.minutes[hour][sub] * traffic,
                        np.asarray(deadline, float), rates, capacity)


@lru_cache(maxsize=1)
def markets() -> dict[int, Market]:
    zones = load_zones()
    lookup = TravelLookup(pd.read_parquet(TRAVEL), zones)
    d = pd.read_parquet(PROCESSED / "demand_hourly.parquet")
    d = d[(d.index >= "2026-04-01") & (d.index < "2026-07-01")]
    w = d.mean()
    w.index = w.index.astype(int)
    return {h: Market(h, lookup, zones, w) for h in HUBS}


def random_instance(rng: np.random.Generator, n: int, rates: PayRates) -> tuple[Instance, dict]:
    m = markets()[int(rng.choice(list(HUBS)))]
    hour = int(rng.choice(OPEN_HOURS))
    dest = 1 + rng.choice(len(m.zones), n, p=m.prob)
    solo = m.minutes[hour][0, dest]
    deadline = np.maximum(rng.uniform(30, 90, n), solo + 5)   # promised within 30-90 minutes
    return m.instance(dest, deadline, hour, rates), {"hub": m.hub, "hour": hour, "dest": dest}
