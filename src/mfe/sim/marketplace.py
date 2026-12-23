"""SimPy marketplace: one synthetic store, one operating day. All results are SIMULATED.

Orders arrive at a rate proportional to the ACTUAL ride demand around the store. Drivers are
scheduled per hour in advance from a forecast. Every few minutes the dispatcher bundles waiting
orders and gives routes to idle scheduled drivers; a bundle may be held briefly to fill up.
If no scheduled driver is free and an order is about to run late, the route is offered to
on-demand drivers, with the pay raised after each refusal (simulated acceptance).

Every random draw (arrivals, destinations, traffic, driver replies) belongs to the order, not to
the event sequence, so two policies on the same seed face the same world.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import simpy

from mfe.optimize.bundling import SOLVERS, STOP_MINUTES, PayRates, route_stats
from mfe.optimize.orders import OPEN_HOURS, Market
from mfe.sim.acceptance import Acceptance

OPEN, CLOSE = OPEN_HOURS[0] * 60, (OPEN_HOURS[-1] + 1) * 60      # minutes of the day
MAX_ROUNDS = 12
BATCH = 8


@dataclass(frozen=True)
class SimConfig:
    """Assumptions, fixed before any policy was compared."""

    orders_per_hour: float = 40.0     # average per store
    wage_per_hour: float = 25.0       # scheduled driver, paid whether busy or idle
    late_penalty: float = 5.0         # credit per late package
    promise_minutes: float = 60.0
    tick: float = 5.0                 # minutes between dispatch decisions
    hold_max: float = 10.0            # longest wait to fill a bundle while a driver is idle
    urgent_slack: float = 12.0        # call an on-demand driver when slack falls below this
    offer_minutes: float = 2.0        # one offer round
    offer_step: float = 0.15          # pay increase after each refusal
    spot_arrival: float = 5.0         # minutes for an on-demand driver to reach the store
    traffic: float = 1.0              # multiplies every travel time
    traffic_sigma: float = 0.15       # log-normal noise per leg
    capacity: int = 4
    accept: Acceptance = field(default_factory=Acceptance)


class World:
    """Random draws for one store-day, shared by every policy."""

    def __init__(self, market: Market, hourly_rate: np.ndarray, cfg: SimConfig, seed):
        rng = np.random.default_rng(seed)
        n = rng.poisson(hourly_rate)
        t = np.concatenate([OPEN + 60 * h + np.sort(rng.uniform(0, 60, k)) for h, k in enumerate(n)])
        self.arrival = t
        self.dest = 1 + rng.choice(len(market.zones), len(t), p=market.prob)
        self.noise = np.exp(rng.normal(0, cfg.traffic_sigma, len(t)))
        self.reply = rng.random((len(t), MAX_ROUNDS))
        self.market = market


class DaySim:
    def __init__(self, world: World, staff: np.ndarray, rates: PayRates, cfg: SimConfig,
                 bundling: str = "optimized"):
        self.w, self.staff, self.rates, self.cfg = world, np.asarray(staff, int), rates, cfg
        self.solve, self.hold = SOLVERS[bundling], bundling != "none"
        n = len(world.arrival)
        self.env = simpy.Environment(initial_time=OPEN)
        self.waiting: list[int] = []
        self.arrived = 0
        self.left_at, self.done_at = np.full(n, np.nan), np.full(n, np.nan)
        self.idle = self.busy = self.target = 0
        self.wage = self.spot_pay = self.sched_minutes = self.spot_minutes = self.busy_minutes = 0.0
        self.sched_packages = self.spot_packages = 0
        self._last = float(OPEN)

    # -- scheduled drivers -------------------------------------------------------------------
    def _accrue(self):
        """Pay every scheduled or still-working driver up to now."""
        dt = self.env.now - self._last
        on_duty = self.idle + self.busy
        self.sched_minutes += on_duty * dt
        self.wage += on_duty * dt * self.cfg.wage_per_hour / 60
        self._last = self.env.now

    def _set_target(self, n: int):
        self._accrue()
        self.target = n
        gap = n - (self.idle + self.busy)
        self.idle += gap if gap > 0 else -min(self.idle, -gap)    # busy drivers finish, then leave

    def _shifts(self):
        for n in self.staff:
            self._set_target(int(n))
            yield self.env.timeout(60)
        self._set_target(0)

    # -- orders and dispatch -----------------------------------------------------------------
    def _orders(self):
        for i, t in enumerate(self.w.arrival):
            yield self.env.timeout(t - self.env.now)
            self.waiting.append(i)
            self.arrived += 1

    def _hour(self) -> int:
        return int(self.env.now // 60) % 24

    def _dispatcher(self):
        n = len(self.w.arrival)
        while self.arrived < n or self.waiting:
            yield self.env.timeout(self.cfg.tick)
            # Oldest first, in batches small enough to solve exactly every time.
            queue = list(self.waiting)
            for k in range(0, len(queue), BATCH):
                self._dispatch(np.array(queue[k:k + BATCH]))

    def _dispatch(self, pool: np.ndarray):
        cfg, now = self.cfg, self.env.now
        solo_min = self.w.market.minutes[self._hour()][0, self.w.dest[pool]] * cfg.traffic
        left = self.w.arrival[pool] + cfg.promise_minutes - now
        if self.idle == 0 and (left - solo_min).min() > cfg.urgent_slack + 15:
            return                                                # nobody to send, nothing pressing
        # Orders that can no longer be on time may still be bundled, just not delayed much more.
        inst = self.w.market.instance(self.w.dest[pool], np.maximum(left, solo_min + 20),
                                      self._hour(), self.rates, cfg.traffic, cfg.capacity)
        jobs = []
        for r in self.solve(inst).routes:
            t, prev, slack = 0.0, 0, np.inf
            for i in r:
                t += inst.minutes[prev, i + 1]
                slack = min(slack, left[i] - t)
                t += STOP_MINUTES
                prev = i + 1
            age = now - self.w.arrival[pool[list(r)]].min()
            jobs.append((slack, age, r))
        for slack, age, r in sorted(jobs):
            urgent = slack < cfg.urgent_slack
            ready = not self.hold or len(r) == cfg.capacity or age >= cfg.hold_max or urgent
            orders = [int(pool[i]) for i in r]
            if ready and self.idle > 0:
                self._accrue()
                self.idle -= 1
                self.busy += 1
                self.env.process(self._scheduled_route(orders))
            elif urgent:
                cost, _, miles, _ = route_stats(inst, r)
                self.env.process(self._spot_route(orders, cost, miles))
            else:
                continue
            for o in orders:
                self.waiting.remove(o)

    def _drive(self, orders: list[int]):
        """Deliver in order; returns the last node."""
        prev = 0
        self.left_at[orders] = self.env.now
        for o in orders:
            leg = self.w.market.minutes[self._hour()][prev, self.w.dest[o]]
            yield self.env.timeout(leg * self.cfg.traffic * self.w.noise[o])
            self.done_at[o] = self.env.now
            yield self.env.timeout(STOP_MINUTES)
            prev = self.w.dest[o]
        return prev

    def _scheduled_route(self, orders):
        t0 = self.env.now
        last = yield from self._drive(orders)
        yield self.env.timeout(self.w.market.minutes[self._hour()][last, 0] * self.cfg.traffic)
        self._accrue()
        self.busy -= 1
        self.busy_minutes += self.env.now - t0
        self.sched_packages += len(orders)
        if self.idle + self.busy < self.target:
            self.idle += 1

    def _spot_route(self, orders, formula_pay, miles):
        cfg, mult = self.cfg, 1.0
        for k in range(MAX_ROUNDS):
            yield self.env.timeout(cfg.offer_minutes)
            if self.w.reply[orders[0], k] < cfg.accept.prob(mult, miles, self._hour()):
                break
            mult += cfg.offer_step
        yield self.env.timeout(cfg.spot_arrival)
        t0 = self.env.now
        yield from self._drive(orders)
        self.spot_pay += mult * formula_pay
        self.spot_minutes += self.env.now - t0
        self.spot_packages += len(orders)

    def run(self) -> dict:
        self.env.process(self._shifts())
        self.env.process(self._orders())
        self.env.process(self._dispatcher())
        self.env.run()
        self._accrue()
        n = len(self.done_at)
        assert not np.isnan(self.done_at).any(), "every order must be delivered"
        wait = self.done_at - self.w.arrival
        late = int((wait > self.cfg.promise_minutes).sum())
        penalty = late * self.cfg.late_penalty
        return {"packages": n, "cost": self.wage + self.spot_pay + penalty, "wage": self.wage,
                "spot_pay": self.spot_pay, "penalty": penalty, "late": late,
                "driver_minutes": self.sched_minutes + self.spot_minutes,
                "sched_minutes": self.sched_minutes, "busy_minutes": self.busy_minutes,
                "sched_packages": self.sched_packages, "spot_packages": self.spot_packages,
                "hold_minutes": float((self.left_at - self.w.arrival).sum()),
                "delivery_minutes": float(wait.sum())}


def simulate_day(world: World, staff, rates: PayRates, cfg: SimConfig, bundling="optimized") -> dict:
    return DaySim(world, staff, rates, cfg, bundling).run()
