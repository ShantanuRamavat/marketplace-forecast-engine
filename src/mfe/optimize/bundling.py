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
from itertools import combinations, permutations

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
    """Cheapest feasible visiting order for every subset of up to ``capacity`` orders."""
    out = [((i,), route_stats(inst, (i,))[0]) for i in range(inst.n)]   # solo is always allowed
    alive = {(i,) for i in range(inst.n)}
    for k in range(2, inst.capacity + 1):
        nxt = set()
        for sub in combinations(range(inst.n), k):
            # Travel times obey no strict triangle rule, so only prune when no subset is feasible.
            if not any(s in alive for s in combinations(sub, k - 1)):
                continue
            best = min(((c, p) for p in permutations(sub)
                        for c, _, _, ok in (route_stats(inst, p),) if ok), default=None)
            if best is not None:
                out.append((best[1], best[0]))
                nxt.add(sub)
        alive = nxt
    return out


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
    s.parameters.num_workers = 4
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


def optimized(inst: Instance, exact_limit: int = 14) -> Plan:
    """Exact when small enough to enumerate quickly, otherwise the routing heuristic."""
    return exact(inst, 5.0) if inst.n <= exact_limit else routing(inst)
