import numpy as np
import pandas as pd
import pytest

from mfe.optimize.bundling import Instance, PayRates
from mfe.sim.marketplace import SimConfig, World, simulate_day
from mfe.sim.planner import PlanParams, draw, naive_quantiles, shared_factor, staff

RATES = PayRates(0.0, 1.7, 0.65)
CFG = SimConfig()


class ToyMarket:
    """Six zones around a store; duck-types optimize.orders.Market."""

    def __init__(self):
        a = np.linspace(0, 2 * np.pi, 7)[:-1]
        xy = np.vstack([[0, 0], 2 * np.c_[np.cos(a), np.sin(a)]])
        d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + 0.5
        self.zones, self.prob = np.arange(6), np.full(6, 1 / 6)
        self.miles = {h: d for h in range(24)}
        self.minutes = {h: 5 * d for h in range(24)}

    def instance(self, dest, deadline, hour, rates, traffic=1.0, capacity=4):
        sub = np.ix_(np.r_[0, dest], np.r_[0, dest])
        return Instance(self.miles[hour][sub], self.minutes[hour][sub] * traffic,
                        np.asarray(deadline, float), rates, capacity)


@pytest.fixture(scope="module")
def world():
    return World(ToyMarket(), np.full(14, 20.0), CFG, 1)


@pytest.mark.parametrize("bundling", ["none", "greedy", "optimized"])
def test_every_order_is_delivered_and_costs_add_up(world, bundling):
    r = simulate_day(world, np.full(14, 6), RATES, CFG, bundling)
    assert r["packages"] == len(world.arrival) == r["sched_packages"] + r["spot_packages"]
    assert np.isclose(r["cost"], r["wage"] + r["spot_pay"] + r["penalty"])
    assert np.isclose(r["wage"], r["sched_minutes"] * CFG.wage_per_hour / 60)
    assert 14 * 6 * 60 - 1e-6 <= r["sched_minutes"] < 14 * 6 * 60 + 600    # shifts plus overtime


def test_same_seed_same_world_and_same_result(world):
    again = World(ToyMarket(), np.full(14, 20.0), CFG, 1)
    np.testing.assert_array_equal(world.arrival, again.arrival)
    assert simulate_day(world, np.full(14, 4), RATES, CFG) == simulate_day(again, np.full(14, 4), RATES, CFG)


def test_no_schedule_means_all_on_demand(world):
    r = simulate_day(world, np.zeros(14), RATES, CFG)
    assert r["wage"] == 0 and r["spot_packages"] == r["packages"] and r["spot_pay"] > 0


def test_staffing_is_a_newsvendor():
    pp = PlanParams(4.0, 10.0)
    assert staff(np.full((1, 1), 40.0), 25, pp)[0] == 10            # known demand: exact cover
    sc = np.random.default_rng(0).normal(40, 12, (4000, 1))
    cheap, dear = staff(sc, 10, pp)[0], staff(sc, 35, pp)[0]
    assert dear < 10 < cheap                                        # uncertainty shifts by cost ratio
    assert staff(sc, 45, pp)[0] == 0                                # a driver who cannot pay off


def test_forecast_draws_match_quantiles_and_correlation():
    rng = np.random.default_rng(0)
    q = np.full((1, 10), 20.0)
    ind, dep = (draw(q - 5, q, q + 5, rho, rng, 20_000)[:, 0] for rho in (0.0, 0.8))
    assert abs(np.median(ind) - 200) < 1 and dep.std() > 2 * ind.std()
    one = draw(q[:, :1] - 5, q[:, :1], q[:, :1] + 5, 0.0, rng, 40_000)[:, 0]
    assert np.allclose(np.quantile(one, [0.1, 0.9]), [15, 25], atol=0.2)


def test_shared_factor_and_naive_band():
    rng = np.random.default_rng(0)
    T, Z, rho = 600, 12, 0.5
    z = np.sqrt(rho) * rng.normal(size=(T, 1)) + np.sqrt(1 - rho) * rng.normal(size=(T, Z))
    cal = pd.DataFrame({"target": np.repeat(np.arange(T), Z), "zone_id": np.tile(np.arange(Z), T),
                        "y": (50 + 5 * z).ravel(), "naive": 50.0, "s": 7.0, "size_bucket": "a", "hband": "b"})
    out = naive_quantiles(cal, cal)
    cover = ((out.y >= out.q10) & (out.y <= out.q90)).mean()
    assert abs(cover - 0.8) < 0.01
    assert abs(shared_factor(out) - rho) < 0.1
