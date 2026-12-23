"""Bundling benchmark on SYNTHETIC orders.

1. Small cases: gap of the routing heuristic and greedy from the proven optimum.
2. Large cases: none vs greedy vs optimized, dispatched to a fixed pool of drivers under
   random traffic, so routes can run late.

    python -m mfe.optimize.benchmark
"""
from __future__ import annotations

import heapq
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mfe.config import REPORTS, SETTINGS
from mfe.optimize.bundling import STOP_MINUTES, exact, greedy, routing, solo
from mfe.optimize.orders import CAPACITY, HUBS, fit_pay_rates, pay_rates, random_instance

SMALL_N, LARGE_N = (6, 10, 14, 18), (30, 60)
N_SMALL, N_LARGE = 40, 40
ORDERS_PER_DRIVER = 4       # driver pool for large cases
TRAFFIC_SIGMA = 0.2         # log-normal noise per leg, same draw for every method


def small_case(args) -> dict:
    n, k = args
    inst, _ = random_instance(np.random.default_rng([SETTINGS.seed, n, k]), n, pay_rates())
    e, g, r, s = exact(inst), greedy(inst), routing(inst, 300), solo(inst)
    return {"n": n, "proven_optimal": e.optimal, "gap_routing": r.cost / e.cost - 1,
            "gap_greedy": g.cost / e.cost - 1, "gap_none": s.cost / e.cost - 1}


def dispatch(inst, plan, drivers: int, noise: np.ndarray) -> tuple[float, float, float]:
    """Serve routes in deadline order with a fixed pool that returns to the store between routes.

    Returns (route pay with realised minutes, driver minutes including the trip back, late orders).
    """
    free = [0.0] * drivers
    heapq.heapify(free)
    pay = busy = late = 0.0
    for r in sorted(plan.routes, key=lambda r: min(inst.deadline[i] for i in r)):
        start = t = heapq.heappop(free)
        mi, prev = 0.0, 0
        for i in r:
            t += inst.minutes[prev, i + 1] * noise[i]
            mi += inst.miles[prev, i + 1]
            late += t > inst.deadline[i]
            t += STOP_MINUTES
            prev = i + 1
        pay += inst.rates.base + inst.rates.per_mile * mi + inst.rates.per_minute * (t - start)
        t += inst.minutes[prev, 0]
        busy += t - start
        heapq.heappush(free, t)
    return pay, busy, late


def large_case(args) -> list[dict]:
    n, k = args
    rng = np.random.default_rng([SETTINGS.seed, n, k])
    inst, _ = random_instance(rng, n, pay_rates())
    noise = np.exp(rng.normal(0, TRAFFIC_SIGMA, n))
    rows = []
    for name, plan in (("none", solo(inst)), ("greedy", greedy(inst)), ("optimized", routing(inst, 1000))):
        pay, busy, late = dispatch(inst, plan, max(n // ORDERS_PER_DRIVER, 1), noise)
        rows.append({"n": n, "case": k, "method": name, "cost_per_package": pay / n,
                     "deliveries_per_hour": 60 * n / busy, "late_share": late / n,
                     "packages_per_route": n / len(plan.routes)})
    return rows


def mean_ci(x) -> dict:
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": x.mean(), "lo": x.mean() - half, "hi": x.mean() + half}


def run(jobs: int = 4) -> dict:
    with ProcessPoolExecutor(jobs) as ex:
        small = pd.DataFrame(ex.map(small_case, [(n, k) for n in SMALL_N for k in range(N_SMALL)], chunksize=5))
        large = pd.DataFrame(sum(ex.map(large_case, [(n, k) for n in LARGE_N for k in range(N_LARGE)],
                                        chunksize=4), []))
    metrics = ["cost_per_package", "deliveries_per_hour", "late_share", "packages_per_route"]
    out = {
        "label": "SYNTHETIC orders on real NYC zones and travel times",
        "pay_rates": fit_pay_rates(),
        "assumptions": {"stores": HUBS, "capacity": CAPACITY, "stop_minutes": STOP_MINUTES,
                        "deadline": "uniform 30-90 minutes, at least solo time + 5",
                        "orders_per_driver": ORDERS_PER_DRIVER, "traffic_sigma": TRAFFIC_SIGMA},
        "gap_from_exact_pct": {
            str(n): {"cases": len(g), "proven_optimal": int(g.proven_optimal.sum()),
                     **{m: {"mean": 100 * g[f"gap_{m}"].mean(), "p95": 100 * g[f"gap_{m}"].quantile(0.95),
                            "max": 100 * g[f"gap_{m}"].max()} for m in ("routing", "greedy", "none")}}
            for n, g in small.groupby("n")},
        "large": {}, "paired_change_pct": {}}
    for n, g in large.groupby("n"):
        out["large"][str(n)] = {m: {c: mean_ci(x[c]) for c in metrics} for m, x in g.groupby("method")}
        w = g.pivot(index="case", columns="method")
        out["paired_change_pct"][str(n)] = {
            f"optimized_vs_{b}": {c: mean_ci(100 * (w[c]["optimized"] / w[c][b] - 1)) for c in metrics[:2]}
            for b in ("none", "greedy")}
    (REPORTS / "bundling.json").write_text(json.dumps(out, indent=2, default=float))
    figure(out)
    return out


def figure(out: dict) -> None:
    from mfe.plotting import SERIES, plt, save

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (c, title) in zip(axes, (("cost_per_package", "Cost per package ($)"),
                                     ("deliveries_per_hour", "Deliveries per driver-hour"),
                                     ("late_share", "Late share"))):
        for j, m in enumerate(("none", "greedy", "optimized")):
            v = [out["large"][str(n)][m][c] for n in LARGE_N]
            x = np.arange(len(LARGE_N)) + (j - 1) * 0.27
            ax.bar(x, [a["mean"] for a in v], 0.24, color=SERIES[j], label=m)
            ax.errorbar(x, [a["mean"] for a in v], [[a["mean"] - a["lo"] for a in v],
                        [a["hi"] - a["mean"] for a in v]], fmt="none", ecolor="#191919", lw=1)
        ax.set_xticks(range(len(LARGE_N)), [f"{n} orders" for n in LARGE_N])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.25)
    axes[0].legend(loc="upper left", ncols=3, fontsize=8, columnspacing=0.8, handlelength=1)
    fig.suptitle("Bundling policies, synthetic orders (bars: mean, lines: 95% CI)", x=0.01, ha="left",
                 fontsize=10, color="#666666")
    save(fig, "bundling")


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in run().items() if k != "assumptions"}, indent=1, default=float))
