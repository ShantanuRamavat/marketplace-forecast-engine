"""Bundle delivery orders from one store into driver routes.

A route leaves the store, visits up to ``capacity`` orders and ends at the last drop-off.
Every order must arrive before its deadline. Route cost is what a driver is paid:

    cost = base + per_mile * miles + per_minute * minutes

Solvers
* ``solo``     one route per order (no bundling)
* ``greedy``   earliest deadline first, cheapest feasible insertion
* ``exact``    integer program: enumerate every feasible route, then pick the cheapest set of
               routes that covers each order once (set partitioning, CP-SAT). Provably optimal.
* ``routing``  OR-Tools routing heuristic for sizes where enumeration is too large
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STOP_MINUTES = 3.0      # hand-over time at each drop-off
CENTS = 100


@dataclass(frozen=True)
class PayRates:
    base: float
    per_mile: float
    per_minute: float


@dataclass
class Instance:
    miles: np.ndarray            # (n+1, n+1); node 0 is the store
    minutes: np.ndarray
    deadline: np.ndarray         # (n,) minutes from now by which order i must arrive
    rates: PayRates
    capacity: int = 4
    n: int = field(init=False)

    def __post_init__(self):
        self.n = len(self.deadline)


@dataclass
class Plan:
    routes: list[tuple[int, ...]]        # order indices (0-based) in visiting order
    cost: float
    minutes: float
    miles: float
    optimal: bool = False

    @property
    def packages(self) -> int:
        return sum(len(r) for r in self.routes)

    @property
    def cost_per_package(self) -> float:
        return self.cost / max(self.packages, 1)

    @property
    def deliveries_per_hour(self) -> float:
        return 60 * self.packages / max(self.minutes, 1e-9)


def route_stats(inst: Instance, route: tuple[int, ...]) -> tuple[float, float, float, bool]:
    """(cost, minutes, miles, meets every deadline) for a route."""
    t = mi = 0.0
    prev, ok = 0, True
    for i in route:
        t += inst.minutes[prev, i + 1]
        mi += inst.miles[prev, i + 1]
        ok &= t <= inst.deadline[i] + 1e-9
        t += STOP_MINUTES
        prev = i + 1
    r = inst.rates
    return r.base + r.per_mile * mi + r.per_minute * t, t, mi, ok


def make_plan(inst: Instance, routes, optimal: bool = False) -> Plan:
    stats = [route_stats(inst, r) for r in routes]
    return Plan([tuple(r) for r in routes], sum(s[0] for s in stats), sum(s[1] for s in stats),
                sum(s[2] for s in stats), optimal)


def solo(inst: Instance) -> Plan:
    return make_plan(inst, [(i,) for i in range(inst.n)])


def greedy(inst: Instance) -> Plan:
    routes: list[tuple[int, ...]] = []
    for i in np.argsort(inst.deadline, kind="stable"):
        i = int(i)
        best, best_add = None, route_stats(inst, (i,))[0]
        for k, r in enumerate(routes):
            if len(r) >= inst.capacity:
                continue
            old = route_stats(inst, r)[0]
            for pos in range(len(r) + 1):
                new = r[:pos] + (i,) + r[pos:]
                c, _, _, ok = route_stats(inst, new)
                if ok and c - old < best_add:
                    best, best_add = (k, new), c - old
        if best is None:
            routes.append((i,))
        else:
            routes[best[0]] = best[1]
    return make_plan(inst, routes)


def feasible_routes(inst: Instance) -> list[tuple[tuple[int, ...], float]]:
    """Cheapest feasible visiting order for every subset of up to ``capacity`` orders.

    Depth-first over visiting orders. A route that misses a deadline is never extended:
    stops after the miss cannot repair it.
    """
    n, rt = inst.n, inst.rates
    minutes, miles, dl = inst.minutes.tolist(), inst.miles.tolist(), inst.deadline.tolist()
    best: dict[int, tuple[float, tuple[int, ...]]] = {}

    def extend(route: tuple[int, ...], mask: int, prev: int, t: float, mi: float) -> None:
        for i in range(n):
            if mask >> i & 1:
                continue
            ti = t + minutes[prev][i + 1]
            if ti > dl[i] + 1e-9 and route:       # a solo trip is always allowed
                continue
            m2, r2 = mask | 1 << i, route + (i,)
            t2, d2 = ti + STOP_MINUTES, mi + miles[prev][i + 1]
            c = rt.base + rt.per_mile * d2 + rt.per_minute * t2
            if m2 not in best or c < best[m2][0]:
                best[m2] = (c, r2)
            if len(r2) < inst.capacity and ti <= dl[i] + 1e-9:
                extend(r2, m2, i + 1, t2, d2)

    extend((), 0, 0, 0.0, 0.0)
    return [(r, c) for c, r in best.values()]


def exact(inst: Instance, time_limit: float = 20.0) -> Plan:
    from ortools.sat.python import cp_model

    cand = feasible_routes(inst)
    m = cp_model.CpModel()
    x = [m.NewBoolVar("") for _ in cand]
    cover = [[] for _ in range(inst.n)]
    for v, (r, _) in zip(x, cand):
        for i in r:
            cover[i].append(v)
    for c in cover:
        m.AddExactlyOne(c)
    m.Minimize(sum(int(round(c * CENTS * 10)) * v for v, (_, c) in zip(x, cand)))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = 1
    status = s.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no solution: {s.StatusName(status)}")
    return make_plan(inst, [r for v, (r, _) in zip(x, cand) if s.Value(v)],
                     optimal=status == cp_model.OPTIMAL)


def routing(inst: Instance, time_limit_ms: int = 300) -> Plan:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n, r = inst.n, inst.rates
    if n == 1:
        return solo(inst)
    end = n + 1                                    # dummy end node: routes finish at the last drop
    mgr = pywrapcp.RoutingIndexManager(n + 2, n, [0] * n, [end] * n)
    model = pywrapcp.RoutingModel(mgr)
    minutes = np.zeros((n + 2, n + 2))
    cost = np.zeros((n + 2, n + 2))
    minutes[:n + 1, :n + 1] = inst.minutes
    minutes[1:n + 1, :] += STOP_MINUTES            # leaving a customer takes the hand-over time
    cost[:n + 1, :n + 1] = r.per_mile * inst.miles
    cost = np.rint((cost + r.per_minute * minutes) * CENTS * 10).astype(int).tolist()
    ticks = np.ceil(minutes * 100 - 1e-6).astype(int).tolist()
    node = [mgr.IndexToNode(i) for i in range(model.Size() + n)]
    cb = model.RegisterTransitCallback(lambda a, b: cost[node[a]][node[b]])
    tb = model.RegisterTransitCallback(lambda a, b: ticks[node[a]][node[b]])
    db = model.RegisterUnaryTransitCallback(lambda a: 1 if 1 <= node[a] <= n else 0)
    model.SetArcCostEvaluatorOfAllVehicles(cb)
    model.SetFixedCostOfAllVehicles(int(round(r.base * CENTS * 10)))
    model.AddDimension(db, 0, inst.capacity, True, "load")
    model.AddDimension(tb, 0, 10_000_000, True, "time")
    time_dim = model.GetDimensionOrDie("time")
    for i in range(n):
        time_dim.CumulVar(mgr.NodeToIndex(i + 1)).SetMax(int(np.floor(inst.deadline[i] * 100 + 1e-6)))
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(time_limit_ms)
    sol = model.SolveWithParameters(p)
    fallback = greedy(inst)
    if sol is None:
        return fallback
    routes = []
    for v in range(n):
        i, rt = model.Start(v), []
        while not model.IsEnd(i):
            if node[i] != 0:
                rt.append(node[i] - 1)
            i = sol.Value(model.NextVar(i))
        if rt:
            routes.append(tuple(rt))
    plan = make_plan(inst, routes)
    return plan if plan.cost <= fallback.cost else fallback


def exact_small(inst: Instance) -> Plan:
    """Same optimum as ``exact`` by dynamic programming over subsets: no solver start-up cost."""
    by_low: list[list[tuple[int, float, tuple[int, ...]]]] = [[] for _ in range(inst.n)]
    for r, c in feasible_routes(inst):
        by_low[min(r)].append((sum(1 << i for i in r), c, r))
    full = (1 << inst.n) - 1
    best: dict[int, tuple[float, tuple | None]] = {0: (0.0, None)}

    def solve(mask: int) -> float:
        if mask in best:
            return best[mask][0]
        low = (mask & -mask).bit_length() - 1          # the lowest uncovered order must be served
        out = (np.inf, None)
        for m, c, r in by_low[low]:
            if m & mask == m:
                v = c + solve(mask ^ m)
                if v < out[0]:
                    out = (v, (m, r))
        best[mask] = out
        return out[0]

    solve(full)
    routes, mask = [], full
    while mask:
        m, r = best[mask][1]
        routes.append(r)
        mask ^= m
    return make_plan(inst, routes, optimal=True)


def optimized(inst: Instance, routing_ms: int = 300) -> Plan:
    """Exact while enumeration is quick, otherwise the routing heuristic."""
    return exact_small(inst) if inst.n <= 10 else routing(inst, routing_ms)


SOLVERS = {"none": solo, "greedy": greedy, "optimized": optimized}
