"""Write the aggregated data files the dashboard reads (dashboard/public/data/*.json).

    python -m mfe.coverage.export

* map.json      H3 cells, zones, and the mean forecast per zone, hour and day type
* network.json  synthetic hubs, coverage and the expansion ranking
* alerts.json   missed forecasts, stale data and slow responses

Reports that do not exist yet are left out and shown as "not measured".
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mfe.config import PROJECT_ROOT, RAW, REPORTS
from mfe.coverage import network as nw
from mfe.data.tables import load_zones

OUT = PROJECT_ROOT / "dashboard" / "public" / "data"
MISS_LIMIT = 0.35          # alert when more than 35% of a zone's hours leave the 80% interval
MIN_MEAN_DEMAND = 5.0      # ignore zones too quiet for the alert to matter
STALE_DAYS = {"trips": 75, "weather forecast": 75, "large events": 75}   # trip files are published about two months late


def _read(name: str) -> dict | None:
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def _cube(prof: pd.DataFrame, col: str, ids: np.ndarray, nd: int) -> list:
    """[day type][hour][zone] nested lists."""
    s = prof.set_index(["weekend", "hour", "zone_id"])[col]
    full = s.reindex(pd.MultiIndex.from_product([[0, 1], range(24), ids]))
    return np.round(full.values.reshape(2, 24, len(ids)).astype(float), nd).tolist()


def map_data(prof: pd.DataFrame, net: nw.Network, hubs: list[int], zones: pd.DataFrame,
             window: list[str]) -> dict:
    cells = nw.load_cells(zones)
    ids = net.zone_ids
    pos = {int(z): i for i, z in enumerate(ids)}
    nearest = net.minutes[:, net.idx(hubs), :].min(1)
    return {
        "window": window, "fold": nw.FOLD, "service_minutes": nw.SERVICE_MINUTES,
        "zones": [{"id": int(r.zone_id), "name": r.zone_name, "borough": r.borough,
                   "lat": round(r.lat, 5), "lon": round(r.lon, 5)} for r in zones.itertuples()],
        "cells": [[r.h3, pos[int(r.zone_id)]] for r in cells.itertuples()],
        # Zones left without any cell: listed, but not drawn.
        "zones_not_drawn": sorted(zones.zone_name[~zones.zone_id.isin(cells.zone_id)].tolist()),
        "q10": _cube(prof, "q10", ids, 1), "q50": _cube(prof, "q50", ids, 1),
        "q90": _cube(prof, "q90", ids, 1), "actual": _cube(prof, "actual", ids, 1),
        "hub_minutes": np.round(nearest.astype(float), 1).tolist(),
    }


def missed_forecasts(pred: pd.DataFrame, names: pd.Series) -> dict:
    """Zones whose actuals left the 80% interval too often in the fold's last seven days."""
    p = pred.sort_values("h").drop_duplicates(["zone_id", "target"])
    last = p[p.target > p.target.max() - pd.Timedelta(days=7)]
    last = last.assign(miss=~((last.y >= last.q10) & (last.y <= last.q90)), over=last.y > last.q90,
                       err=(last.y - last.q50).abs())
    g = last.groupby("zone_id").agg(hours=("miss", "size"), miss_share=("miss", "mean"),
                                    above_share=("over", "mean"), mean_actual=("y", "mean"),
                                    abs_err=("err", "sum"), actual=("y", "sum"))
    g["wape"] = g.abs_err / g.actual.clip(lower=1)
    bad = g[(g.miss_share > MISS_LIMIT) & (g.mean_actual >= MIN_MEAN_DEMAND)]
    bad = bad.sort_values("miss_share", ascending=False)
    return {
        "window": [str(last.target.min()), str(last.target.max())], "limit": MISS_LIMIT,
        "expected_miss_share": 0.2, "overall_miss_share": float(last.miss.mean()),
        "zones_checked": int((g.mean_actual >= MIN_MEAN_DEMAND).sum()), "zones_over_limit": len(bad),
        "zones": [{"zone_id": int(i), "zone_name": names[i], "miss_share": round(r.miss_share, 3),
                   "above_share": round(r.above_share, 3), "wape": round(r.wape, 3),
                   "mean_actual": round(r.mean_actual, 1)} for i, r in bad.head(12).iterrows()],
    }


def stale_data(now: pd.Timestamp) -> list[dict]:
    newest = {}
    q = _read("data_quality.json")
    if q:
        newest["trips"] = pd.Timestamp(q["last_request"])
    w = RAW / "weather" / "weather_forecast.parquet"
    if w.exists():
        newest["weather forecast"] = pd.to_datetime(pd.read_parquet(w, columns=["time"]).time).max()
    e = RAW / "events" / "large_events.parquet"
    if e.exists():
        newest["large events"] = pd.to_datetime(pd.read_parquet(e, columns=["start_date_time"]).start_date_time).max()
    out = []
    for k, limit in STALE_DAYS.items():
        age = (now - newest[k]).total_seconds() / 86400 if k in newest else None
        out.append({"source": k, "newest": str(newest[k]) if k in newest else None,
                    "age_days": None if age is None else round(age, 1), "limit_days": limit,
                    "status": "unknown" if age is None else "stale" if age > limit else "ok"})
    return out


def slow_responses() -> list[dict]:
    """Slowest measured p95 of the forecast endpoint against the target in each latency report."""
    out = []
    for p in sorted(REPORTS.glob("latency_*.json")):
        d = json.loads(p.read_text())
        runs = [r for r in d.get("forecast", []) if "p95_ms" in r]
        if not runs:
            continue
        worst = max(runs, key=lambda r: r["p95_ms"])
        target = d.get("slo", {}).get("p95_ms")
        out.append({"report": p.name, "p95_ms": worst["p95_ms"], "target_ms": target,
                    "status": "unknown" if target is None else "slow" if worst["p95_ms"] > target else "ok"})
    return out


def run() -> dict[str, int]:
    zones = load_zones()
    cov = nw.run()
    pred = nw.load_predictions()
    prof = nw.hourly_profile(pred)
    net = nw.build_network(prof, zones)
    hubs = [h["zone_id"] for h in cov["hubs"]]
    now = pd.Timestamp.now().floor("s")
    acc = _read("forecast_backtest.json")
    names = zones.set_index("zone_id").zone_name
    ranking = pd.read_csv(REPORTS / "coverage_expansion.csv")
    files = {
        "map": map_data(prof, net, hubs, zones, cov["forecast_window"]),
        "network": {**{k: cov[k] for k in ("label", "assumptions", "hubs", "order_share_covered",
                                           "synthetic_orders_per_day", "h3_cells", "coverage_by_hour",
                                           "greedy_expansion", "zones_ranked")},
                    "ranking": ranking.head(25).round(3).to_dict("records")},
        "alerts": {"generated_at": str(now), "missed_forecasts": missed_forecasts(pred, names),
                   "stale_data": stale_data(now), "slow_responses": slow_responses(),
                   "backtest": acc["headline"] if acc else None},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for k, v in files.items():
        # NaN is not valid JSON; a missing zone-hour becomes null.
        s = json.dumps(v, separators=(",", ":"), default=float).replace("NaN", "null")
        (OUT / f"{k}.json").write_text(s, encoding="utf-8")
        sizes[k] = len(s) // 1024
    return sizes


if __name__ == "__main__":
    print("KiB written:", run())
