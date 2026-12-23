"""H3 coverage, coverage gaps and expansion ranking for a SYNTHETIC delivery network.

The ride data has no delivery orders and no stores, so both are synthetic and labelled so:

* orders  = ORDERS_PER_RIDE x forecast ride pickups in the zone
* hubs    = the busiest zones, kept at least HUB_SPACING_KM apart

Everything else is measured: demand comes from the backtest fold before the holdout,
travel times from observed trips, and driver cost from a pay formula fitted on real pay.

A zone is covered in a given hour when some hub reaches it within SERVICE_MINUTES. H3 cells
take the status of their zone and an equal share of its demand.

Candidates for a new hub are ranked on two measures, each turned into a percentile and
averaged: synthetic orders per day that no current hub reaches, and estimated cost per
package (driver pay for a single drop-off plus the hub's daily fixed cost per order).

    python -m mfe.coverage.network
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, REPORTS
from mfe.data.tables import load_zones

FOLD = "roll6"                       # last backtest fold; ends the day before the holdout
ORDERS_PER_RIDE = 0.02               # assumption
N_HUBS = 12                          # assumption
HUB_SPACING_KM = 4.0                 # assumption
SERVICE_MINUTES = 20.0               # assumption
HUB_FIXED_PER_DAY = 1500.0           # assumption, dollars; sensitivity below
FIXED_GRID = (0.0, 1500.0, 3000.0)
HANDOVER_MINUTES = 3.0
MIN_COMMERCIAL_SQFT = 1e6            # a candidate zone needs commercial space: no parks or cemeteries
MIN_ORDERS_PER_DAY = 20.0            # smaller candidate service areas are not ranked


def load_cells(zones: pd.DataFrame, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """zone_id -> H3 cell, making sure small zones keep a cell.

    zone_h3.parquet gives each cell to one zone, which leaves out a few small, busy zones such
    as Times Square. Each of them takes the free cell nearest its centre from a neighbour that
    has another one.
    """
    import h3

    c = (pd.read_parquet(PROCESSED / "zone_h3.parquet") if cells is None else cells).copy()
    owner = dict(zip(c.h3, c.zone_id))
    res = h3.get_resolution(c.h3.iloc[0])
    lost = zones[~zones.zone_id.isin(c.zone_id)]
    taken = set()
    for r in lost.itertuples():
        near = [x for x in h3.grid_disk(h3.latlng_to_cell(r.lat, r.lon, res), 1) if x in owner]
        near.sort(key=lambda x: h3.great_circle_distance(h3.cell_to_latlng(x), (r.lat, r.lon)))
        count = pd.Series(owner).value_counts()
        for x in near:
            if x not in taken and count[owner[x]] > 1:
                owner[x] = r.zone_id
                taken.add(x)
                break
    return pd.DataFrame({"zone_id": [int(v) for v in owner.values()], "h3": list(owner)})


def hourly_profile(pred: pd.DataFrame) -> pd.DataFrame:
    """Mean forecast, actual and interval per zone, day type and hour of day.

    Each target hour is forecast from up to four origins; only the freshest one is used.
    """
    p = pred.sort_values("h").drop_duplicates(["zone_id", "target"])
    p = p.assign(hour=p.target.dt.hour, weekend=(p.target.dt.dayofweek >= 5).astype(int),
                 hit=((p.y >= p.q10) & (p.y <= p.q90)).astype(float), abs_err=(p.y - p.q50).abs())
    return p.groupby(["zone_id", "weekend", "hour"]).agg(
        n=("y", "size"), actual=("y", "mean"), q10=("q10", "mean"), q50=("q50", "mean"),
        q90=("q90", "mean"), coverage=("hit", "mean"), mae=("abs_err", "mean")).reset_index()


def pick_hubs(zones: pd.DataFrame, daily: pd.Series, n: int = N_HUBS,
              spacing_km: float = HUB_SPACING_KM) -> list[int]:
    """Busiest eligible zones first, skipping any too close to a hub already chosen."""
    z = zones[(zones.is_airport == 0)].set_index("zone_id")
    order = daily.reindex(z.index).fillna(0).sort_values(ascending=False).index
    hubs: list[int] = []
    for i in order:
        d = [np.hypot((z.lat[i] - z.lat[j]) * 111.2, (z.lon[i] - z.lon[j]) * 84.2) for j in hubs]
        if not d or min(d) >= spacing_km:
            hubs.append(int(i))
        if len(hubs) == n:
            break
    return hubs


@dataclass
class Network:
    zone_ids: np.ndarray
    minutes: np.ndarray     # (24, origin zone, destination zone)
    miles: np.ndarray
    orders: np.ndarray      # (24, zone) synthetic orders per hour, average day
    pay: tuple[float, float, float]      # base, per mile, per minute

    def idx(self, ids) -> np.ndarray:
        pos = {z: i for i, z in enumerate(self.zone_ids)}
        return np.array([pos[i] for i in ids], dtype=int)

    def reach(self, hubs: np.ndarray, limit: float = SERVICE_MINUTES) -> np.ndarray:
        """(24, zone): covered by at least one hub."""
        return (self.minutes[:, hubs, :] <= limit).any(1)

    def solo_cost(self) -> np.ndarray:
        """Driver pay for one drop-off from each origin: (24, origin, destination)."""
        a, b, c = self.pay
        return a + b * self.miles + c * (self.minutes + HANDOVER_MINUTES)


def rank_candidates(net: Network, hubs: list[int], eligible: np.ndarray,
                    fixed: float = HUB_FIXED_PER_DAY, limit: float = SERVICE_MINUTES,
                    min_orders: float = MIN_ORDERS_PER_DAY) -> pd.DataFrame:
    h = net.idx(hubs)
    gap = ~net.reach(h, limit)
    cost = net.solo_cost()
    rows = []
    for i in np.flatnonzero(eligible):
        if i in h:
            continue
        near = net.minutes[:, i, :] <= limit
        own = net.orders * near
        new = own * gap
        total, added = own.sum(), new.sum()
        if added < min_orders:
            continue
        drive = (new * cost[:, i, :]).sum() / added
        rows.append((int(net.zone_ids[i]), added, total, drive, drive + fixed / added))
    df = pd.DataFrame(rows, columns=["zone_id", "new_orders_per_day", "orders_in_reach_per_day",
                                     "driver_cost_per_package", "cost_per_package"])
    if df.empty:
        return df.assign(score=[], rank=[])
    df["score"] = (df.new_orders_per_day.rank(pct=True)
                   + df.cost_per_package.rank(pct=True, ascending=False)) / 2
    df = df.sort_values(["score", "new_orders_per_day"], ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def greedy_expansion(net: Network, hubs: list[int], eligible: np.ndarray, n: int = 8,
                     limit: float = SERVICE_MINUTES) -> list[dict]:
    """Open hubs one at a time, each time taking the zone that adds most uncovered orders.

    The plain ranking scores every candidate alone, so its top zones can overlap.
    """
    cov = net.reach(net.idx(hubs), limit)
    total, out = net.orders.sum(), []
    for _ in range(n):
        add = np.array([(net.orders * ~cov * (net.minutes[:, i, :] <= limit)).sum() if ok else -1
                        for i, ok in enumerate(eligible)])
        i = int(add.argmax())
        if add[i] <= 0:
            break
        cov |= net.minutes[:, i, :] <= limit
        out.append({"zone_id": int(net.zone_ids[i]), "added_orders_per_day": float(add[i]),
                    "order_share_covered": float((net.orders * cov).sum() / total)})
    return out


def build_network(profile: pd.DataFrame, zones: pd.DataFrame) -> Network:
    from mfe.pay.model import TRAIN_MONTH, TRAVEL, TravelLookup, _ols

    ids = zones.zone_id.values
    lookup = TravelLookup(pd.read_parquet(TRAVEL), zones)
    n = len(ids)
    pu, do = np.repeat(ids, n), np.tile(ids, n)
    miles, minutes = (np.empty((24, n, n), np.float32) for _ in range(2))
    for hr in range(24):
        e = lookup(pu, do, np.full(n * n, hr))
        miles[hr] = e.exp_miles.values.reshape(n, n)
        minutes[hr] = e.exp_minutes.values.reshape(n, n)
    # Average day = 5 weekdays + 2 weekend days.
    w = profile.weekend.map({0: 5 / 7, 1: 2 / 7})
    avg = (profile.q50 * w).groupby([profile.hour, profile.zone_id]).sum().unstack()
    orders = avg.reindex(index=range(24), columns=ids).fillna(0).values * ORDERS_PER_RIDE
    t = pd.read_parquet(PROCESSED / f"pay_trips_{TRAIN_MONTH}.parquet",
                        columns=["miles", "minutes", "driver_pay"])
    return Network(ids, minutes, miles, orders, tuple(float(x) for x in
                                                      _ols(t.miles, t.minutes, t.driver_pay)))


def load_predictions(fold: str = FOLD) -> pd.DataFrame:
    p = pd.read_parquet(PROCESSED / "predictions" / f"lgbm_{fold}.parquet",
                        columns=["target", "zone_id", "h", "y", "q10", "q50", "q90"])
    assert p.target.max() < pd.Timestamp("2026-09-06"), "holdout data must not be used here"
    return p


def run() -> dict:
    from scipy.stats import spearmanr

    zones = load_zones()
    pred = load_predictions()
    prof = hourly_profile(pred)
    net = build_network(prof, zones)
    daily = pd.Series(net.orders.sum(0) / ORDERS_PER_RIDE, index=net.zone_ids)
    hubs = pick_hubs(zones, daily)
    cov = net.reach(net.idx(hubs))
    eligible = ((zones.is_airport == 0) & (zones.borough != "EWR")
                & (zones.comarea >= MIN_COMMERCIAL_SQFT)).values
    name = zones.set_index("zone_id").zone_name
    boro = zones.set_index("zone_id").borough

    ranks = {f: rank_candidates(net, hubs, eligible, fixed=f) for f in FIXED_GRID}
    top = ranks[HUB_FIXED_PER_DAY]
    top.insert(1, "zone_name", top.zone_id.map(name))
    top.insert(2, "borough", top.zone_id.map(boro))
    top.to_csv(REPORTS / "coverage_expansion.csv", index=False, float_format="%.4f")

    sens = {}
    base = top.set_index("zone_id")
    for f, r in ranks.items():
        r = r.set_index("zone_id")
        common = base.index.intersection(r.index)
        sens[f"hub_fixed_{f:.0f}"] = {
            "spearman_vs_base": float(spearmanr(base.score[common], r.score[common])[0]),
            "top10_overlap": len(set(base.index[:10]) & set(r.index[:10]))}
    for lim in (15.0, 25.0):
        r = rank_candidates(net, hubs, eligible, limit=lim)
        sens[f"service_minutes_{lim:.0f}"] = {
            "top10_overlap": len(set(base.index[:10]) & set(r.zone_id[:10])),
            "order_share_covered_now": float((net.orders * net.reach(net.idx(hubs), lim)).sum()
                                             / net.orders.sum())}

    cells = load_cells(zones)
    pos = pd.Series(range(len(net.zone_ids)), index=net.zone_ids)
    c_cov = cov[:, pos[cells.zone_id].values]
    by_hour = [{"hour": h, "order_share_covered": float((net.orders[h] * cov[h]).sum()
                                                        / net.orders[h].sum()),
                "cells_covered": int(c_cov[h].sum())} for h in range(24)]
    steps = greedy_expansion(net, hubs, eligible)
    for s in steps:
        s["zone_name"] = name[s["zone_id"]]
    out = {
        "label": "SYNTHETIC delivery orders and hubs; demand forecast, travel times and pay formula "
                 "are from real trips",
        "fold": FOLD, "forecast_window": [str(pred.target.min()), str(pred.target.max())],
        "assumptions": {"orders_per_ride": ORDERS_PER_RIDE, "hubs": N_HUBS,
                        "hub_spacing_km": HUB_SPACING_KM, "service_minutes": SERVICE_MINUTES,
                        "hub_fixed_dollars_per_day": HUB_FIXED_PER_DAY,
                        "handover_minutes": HANDOVER_MINUTES,
                        "min_commercial_sqft": MIN_COMMERCIAL_SQFT,
                        "min_new_orders_per_day": MIN_ORDERS_PER_DAY, "one_order_per_trip": True},
        "pay_formula": dict(zip(("base", "per_mile", "per_minute"), net.pay)),
        "hubs": [{"zone_id": h, "zone_name": name[h], "borough": boro[h]} for h in hubs],
        "synthetic_orders_per_day": float(net.orders.sum()),
        "order_share_covered": float((net.orders * cov).sum() / net.orders.sum()),
        "h3_cells": len(cells), "h3_cells_always_covered": int(c_cov.all(0).sum()),
        "h3_cells_never_covered": int((~c_cov).all(0).sum()),
        "h3_cells_covered_mean_share": float(c_cov.mean()),
        "coverage_by_hour": by_hour, "zones_ranked": len(top),
        "expansion_top10": top.head(10).to_dict("records"),
        "greedy_expansion": steps, "sensitivity": sens,
    }
    (REPORTS / "coverage.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k not in ("coverage_by_hour",)}, indent=1,
                     default=float))
