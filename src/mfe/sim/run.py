"""Policy comparison in the SIMULATED marketplace.

Headline: change in simulated cost per package when drivers are scheduled from our forecast
instead of the seasonal naive, with the same optimizer, planner and random draws.

    python -m mfe.sim.run --folds roll4 roll5 roll6 --jobs 4
    python -m mfe.sim.run --folds holdout --tag holdout        # once, at the very end

Drivers for 08:00-22:00 are planned from the forecast made at 06:00 the same day.
Order volume per store = a constant x actual ride demand in its zones. The constant, the pilot
and every forecast's error model come from the four calibration weeks before the first test fold.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, REPORTS, SETTINGS
from mfe.optimize.orders import HUBS, OPEN_HOURS, fit_pay_rates, markets, pay_rates
from mfe.sim.acceptance import Acceptance
from mfe.sim.marketplace import SimConfig, World, simulate_day
from mfe.sim.planner import PlanParams, draw, naive_quantiles, shared_factor, staff

PRED = PROCESSED / "predictions"
PLAN_HOUR = 6
FORECASTS = ("naive_point", "naive_dist", "lgbm_median", "lgbm_dist", "oracle")
PPH_GRID = np.round(np.arange(1.5, 6.6, 0.5), 2)
PILOT_DAYS = 6
BASE = SimConfig()
# name -> (true world, what the planner believes; None = the same)
SENSITIVITY = {
    "accept_low": (replace(BASE, accept=Acceptance(intercept=-0.8)), None),
    "accept_high": (replace(BASE, accept=Acceptance(intercept=1.6)), None),
    "traffic_plus30": (replace(BASE, traffic=1.3), None),
    "traffic_plus30_unplanned": (replace(BASE, traffic=1.3), BASE),
    "orders_10_per_hour": (replace(BASE, orders_per_hour=10), None),
    "orders_100_per_hour": (replace(BASE, orders_per_hour=100), None),
    "wage_18": (replace(BASE, wage_per_hour=18), None),
    "wage_35": (replace(BASE, wage_per_hour=35), None),
    "late_penalty_0": (replace(BASE, late_penalty=0), None),
    "late_penalty_20": (replace(BASE, late_penalty=20), None),
}
COLS = ["origin", "target", "zone_id", "y", "naive", "q10", "q50", "q90", "s", "size_bucket", "hband"]


@lru_cache(maxsize=8)
def load(fold: str, part: str) -> pd.DataFrame:
    """Rows planned at 06:00 for the same day's opening hours."""
    if part == "test":
        d = pd.read_parquet(PRED / f"lgbm_{fold}.parquet", columns=COLS)
    else:
        d = pd.read_parquet(PRED / f"raw_{fold}_cal.parquet",
                            columns=[c if c not in ("q10", "q90") else c + "_raw" for c in COLS])
        d = d.rename(columns={"q10_raw": "q10", "q90_raw": "q90"})
    d = d[(d.origin.dt.hour == PLAN_HOUR) & d.target.dt.hour.isin(OPEN_HOURS)]
    return d[d.origin.dt.normalize() == d.target.dt.normalize()]


@lru_cache(maxsize=64)
def area(fold: str, part: str, hub: int) -> pd.DataFrame:
    d = load(fold, part)
    return d[d.zone_id.isin(markets()[hub].zones)].sort_values(["target", "zone_id"])


def _grid(d: pd.DataFrame, col: str) -> np.ndarray:
    return d[col].values.reshape(len(OPEN_HOURS), -1).astype(float)


def orders_per_ride(fold: str, hub: int, cfg: SimConfig) -> float:
    cal = area(fold, "cal", hub)
    return cfg.orders_per_hour / cal.groupby("target").y.sum().mean()


@lru_cache(maxsize=256)
def pilot(fold: str, hub: int, cfg: SimConfig, bundling: str) -> PlanParams:
    """Measure spot cost and driver productivity on calibration days with known demand."""
    cal, k = area(fold, "cal", hub), orders_per_ride(fold, hub, cfg)
    days = np.sort(cal.origin.unique())
    days = days[np.linspace(0, len(days) - 1, PILOT_DAYS).astype(int)]
    rates = [k * _grid(cal[cal.origin == d], "y").sum(1) for d in days]
    worlds = [World(markets()[hub], r, cfg, [SETTINGS.seed, hub, i, 10_000]) for i, r in enumerate(rates)]
    none = [simulate_day(w, np.zeros(len(OPEN_HOURS)), pay_rates(), cfg, bundling) for w in worlds]
    spot = sum(r["cost"] for r in none) / sum(r["packages"] for r in none)

    def cost(pph):
        pp = PlanParams(float(pph), spot)
        return sum(simulate_day(w, staff(r[None], cfg.wage_per_hour, pp), pay_rates(), cfg,
                                bundling)["cost"] for w, r in zip(worlds, rates))

    return PlanParams(float(min(PPH_GRID, key=cost)), float(spot))


def order_scenarios(forecast: str, d: pd.DataFrame, cal: pd.DataFrame, k: float, rng) -> np.ndarray:
    if forecast == "naive_point":
        return k * _grid(d, "naive").sum(1)[None]
    if forecast == "lgbm_median":
        return k * _grid(d, "q50").sum(1)[None]
    if forecast == "oracle":
        total = np.repeat(_grid(d, "y").sum(1)[None], 400, axis=0)
    else:
        if forecast == "naive_dist":
            d, cal = naive_quantiles(cal, d), naive_quantiles(cal, cal)
        total = draw(_grid(d, "q10"), _grid(d, "q50"), _grid(d, "q90"), shared_factor(cal), rng)
    return rng.poisson(k * total).astype(float)


def one_day(args) -> list[dict]:
    fold, first, hub, day, seed, scenario, cfg, belief, policies = args
    d = area(fold, "test", hub)
    d = d[d.origin == day]
    k = orders_per_ride(first, hub, cfg)
    actual = k * _grid(d, "y").sum(1)
    tag = [SETTINGS.seed, hub, int(pd.Timestamp(day).dayofyear), pd.Timestamp(day).year, seed]
    world = World(markets()[hub], actual, cfg, tag)
    rows = []
    for forecast, bundling in policies:
        pp = pilot(first, hub, belief, bundling)
        sc = order_scenarios(forecast, d, area(first, "cal", hub), k, np.random.default_rng(tag + [1]))
        n = staff(sc, belief.wage_per_hour, pp)
        r = simulate_day(world, n, pay_rates(), cfg, bundling)
        rows.append({"scenario": scenario, "fold": fold, "hub": hub, "day": pd.Timestamp(day),
                     "seed": seed, "forecast": forecast, "bundling": bundling,
                     "staffed_hours": int(n.sum()), "forecast_abs_error": np.abs(sc.mean(0) - actual).sum(),
                     "expected_orders": actual.sum(), **r})
    return rows


def _metrics(g: pd.DataFrame) -> dict:
    p = g.packages.sum()
    return {"cost_per_package": g.cost.sum() / p, "deliveries_per_hour": 60 * p / g.driver_minutes.sum(),
            "late_share": g.late.sum() / p, "spot_share": g.spot_packages.sum() / p,
            "hold_minutes": g.hold_minutes.sum() / p, "delivery_minutes": g.delivery_minutes.sum() / p,
            "driver_busy_share": g.busy_minutes.sum() / max(g.sched_minutes.sum(), 1e-9),
            "staffed_hours_per_day": g.staffed_hours.mean(),
            "planned_volume_wape": g.forecast_abs_error.sum() / g.expected_orders.sum()}


def compare(df: pd.DataFrame, a: tuple, b: tuple, n_boot: int = 4000) -> dict:
    """Policy a vs b on the same store-days; 95% CI from resampling whole calendar days."""
    def daily(p):
        g = df[(df.forecast == p[0]) & (df.bundling == p[1])]
        return g.groupby("day")[["cost", "packages", "driver_minutes", "late"]].sum()

    x, y = daily(a), daily(b)
    assert (x.packages == y.packages).all(), "policies must face the same orders"
    ix = np.random.default_rng(0).integers(len(x), size=(n_boot, len(x)))

    def pct(col):
        u, v = x[col].values, y[col].values
        boot = 100 * (u[ix].sum(1) / v[ix].sum(1) - 1)
        return {"pct": 100 * (u.sum() / v.sum() - 1), "lo": np.quantile(boot, 0.025),
                "hi": np.quantile(boot, 0.975)}

    c, m = pct("cost"), pct("driver_minutes")
    n = x.packages.values
    late = (x.late - y.late).values
    boot = 100 * late[ix].sum(1) / n[ix].sum(1)
    return {"cost_per_package": c,
            "deliveries_per_hour": {"pct": 100 * (1 / (1 + m["pct"] / 100) - 1),
                                    "lo": 100 * (1 / (1 + m["hi"] / 100) - 1),
                                    "hi": 100 * (1 / (1 + m["lo"] / 100) - 1)},
            "late_share_points": {"diff": 100 * late.sum() / n.sum(), "lo": np.quantile(boot, 0.025),
                                  "hi": np.quantile(boot, 0.975)},
            "days_a_cheaper": float((x.cost < y.cost).mean()), "days": len(x)}


def tasks(folds, seeds, scenarios, policies, day_step=1, hubs=tuple(HUBS)):
    out = []
    for name, (cfg, belief) in scenarios.items():
        for f in folds:
            for day in np.sort(load(f, "test").origin.unique())[::day_step]:
                out += [(f, folds[0], h, day, s, name, cfg, belief or cfg, policies)
                        for h in hubs for s in range(seeds)]
    # Keep one store and scenario together so each worker reuses its pilot.
    return sorted(out, key=lambda t: (t[5], t[2]))


def run(folds, seeds=2, jobs=4, day_step=1, sens_step=4, tag="") -> dict:
    opt = [(f, "optimized") for f in FORECASTS]
    base = tasks(folds, seeds, {"base": (BASE, None)},
                 tuple(opt + [("lgbm_dist", "none"), ("lgbm_dist", "greedy")]), day_step)
    sens = tasks(folds, 1, SENSITIVITY, tuple(opt), sens_step) if sens_step else []
    with ProcessPoolExecutor(jobs) as ex:
        todo, rows, t0 = base + sens, [], time.time()
        for i, r in enumerate(ex.map(one_day, todo, chunksize=max(len(base) // (jobs * 6), 1)), 1):
            rows += r
            if i % 100 == 0:
                print(f"{i}/{len(todo)} store-days, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    suffix = f"_{tag}" if tag else ""
    df.to_csv(REPORTS / f"simulation_runs{suffix}.csv", index=False, float_format="%.3f")
    L, N, O = ("lgbm_dist", "optimized"), ("naive_dist", "optimized"), ("oracle", "optimized")
    b = df[df.scenario == "base"]
    out = {
        "label": "SIMULATED: synthetic orders, simulated driver acceptance, real demand and forecasts",
        "folds": list(folds), "days": int(b.day.nunique()), "stores": HUBS, "seeds": seeds,
        "store_days_per_policy": int(len(b) / 7), "packages_per_policy": int(b[b.forecast == "oracle"].packages.sum()),
        "assumptions": asdict(BASE), "pay_rates": fit_pay_rates(),
        "policies": {f"{f}|{u}": _metrics(g) for (f, u), g in b.groupby(["forecast", "bundling"])},
        "headline": {
            "lgbm_dist_vs_naive_point": compare(b, L, ("naive_point", "optimized")),
            "lgbm_dist_vs_naive_dist": compare(b, L, N),
            "lgbm_median_vs_naive_point": compare(b, ("lgbm_median", "optimized"), ("naive_point", "optimized")),
            "lgbm_dist_vs_lgbm_median": compare(b, L, ("lgbm_median", "optimized")),
            "oracle_vs_lgbm_dist": compare(b, O, L)},
        "bundling": {"optimized_vs_none": compare(b, L, ("lgbm_dist", "none")),
                     "optimized_vs_greedy": compare(b, L, ("lgbm_dist", "greedy"))},
        "sensitivity": {},
    }
    if sens:
        for name in ["base", *SENSITIVITY]:
            g = df[(df.scenario == name) & (df.seed == 0) & (df.bundling == "optimized")]
            g = g[g.day.isin(df[df.scenario == next(iter(SENSITIVITY))].day.unique())]
            out["sensitivity"][name] = {
                "cost_per_package": {f: _metrics(x)["cost_per_package"] for f, x in g.groupby("forecast")},
                "lgbm_dist_vs_naive_dist": compare(g, L, N),
                "lgbm_dist_vs_naive_point": compare(g, L, ("naive_point", "optimized")),
                "oracle_vs_lgbm_dist": compare(g, O, L)}
    (REPORTS / f"simulation{suffix}.json").write_text(json.dumps(out, indent=2, default=float))
    figure(out, suffix)
    return out


def figure(out: dict, suffix: str) -> None:
    from mfe.plotting import INK2, SERIES, plt, save

    items = [("LightGBM distribution vs naive point", out["headline"]["lgbm_dist_vs_naive_point"]),
             ("LightGBM distribution vs naive distribution", out["headline"]["lgbm_dist_vs_naive_dist"]),
             ("Perfect forecast vs LightGBM distribution", out["headline"]["oracle_vs_lgbm_dist"])]
    items += [(f"Row 2 with {k.replace('_', ' ')}", v["lgbm_dist_vs_naive_dist"])
              for k, v in out["sensitivity"].items() if k != "base"]
    fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.36 * len(items)))
    for i, (_, r) in enumerate(items):
        c, color = r["cost_per_package"], SERIES[0] if i < 3 else SERIES[1]
        ax.plot([c["lo"], c["hi"]], [i, i], color=color)
        ax.plot(c["pct"], i, "o", color=color, ms=7)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(items)), [k for k, _ in items])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in simulated cost per package, %, 95% interval (below 0: the first is cheaper)")
    ax.set_title("What a better forecast is worth (simulated)")
    save(fig, f"simulation_headline{suffix}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["roll4", "roll5", "roll6"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--day-step", type=int, default=1)
    ap.add_argument("--sens-step", type=int, default=4, help="use every k-th day; 0 skips sensitivity")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    r = run(a.folds, a.seeds, a.jobs, a.day_step, a.sens_step, a.tag)
    for k, v in r["policies"].items():
        print(f"{k:24s}", {m: round(x, 3) for m, x in v.items()})
    for part in ("headline", "bundling"):
        for k, v in r[part].items():
            print(f"{k:30s}", {m: round(x, 2) for m, x in v["cost_per_package"].items()})
    for k, v in r["sensitivity"].items():
        c, o = v["lgbm_dist_vs_naive_dist"]["cost_per_package"], v["oracle_vs_lgbm_dist"]["cost_per_package"]
        print(f"{k:26s} vs naive_dist {c['pct']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]  oracle {o['pct']:+.2f}")
