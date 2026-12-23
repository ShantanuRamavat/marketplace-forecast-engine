import numpy as np
import pytest

from mfe.optimize.bundling import (Instance, PayRates, exact, exact_small, greedy, make_plan,
                                   route_stats, routing, solo)

RATES = PayRates(4.0, 0.9, 0.4)


def random_instance(seed, n=6, capacity=3, slack=(5, 40)):
    rng = np.random.default_rng(seed)
    xy = np.vstack([[0, 0], rng.uniform(-3, 3, (n, 2))])
    miles = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) * 1.3
    minutes = miles * 5 + 1
    np.fill_diagonal(minutes, 0)
    return Instance(miles, minutes, minutes[0, 1:] + rng.uniform(*slack, n), RATES, capacity)


def _partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in _partitions(rest):
        for i, block in enumerate(p):
            for pos in range(len(block) + 1):
                yield p[:i] + [block[:pos] + (first,) + block[pos:]] + p[i + 1:]
        yield [(first,)] + p


def brute_force(inst):
    best = np.inf
    for p in _partitions(list(range(inst.n))):
        if all(len(r) <= inst.capacity for r in p):
            s = [route_stats(inst, r) for r in p]
            if all(x[3] for x in s):
                best = min(best, sum(x[0] for x in s))
    return best


@pytest.mark.parametrize("seed", range(5))
def test_exact_matches_brute_force(seed):
    inst = random_instance(seed)
    assert np.isclose(exact(inst).cost, brute_force(inst), atol=0.01)
    assert np.isclose(exact_small(inst).cost, exact(inst).cost, atol=0.01)


@pytest.mark.parametrize("solver", [solo, greedy, exact, exact_small, routing])
def test_plans_are_feasible_and_ordered(solver):
    for seed in range(4):
        inst = random_instance(seed, n=10, capacity=4)
        plan = solver(inst)
        assert sorted(i for r in plan.routes for i in r) == list(range(inst.n))
        assert all(len(r) <= inst.capacity and route_stats(inst, r)[3] for r in plan.routes)
        assert exact(inst).cost - 0.01 <= plan.cost <= solo(inst).cost + 1e-9


def test_tight_deadlines_prevent_bundling():
    inst = random_instance(0, slack=(0, 0.1))
    assert len(exact(inst).routes) >= inst.n - 1
    assert make_plan(inst, [(0,), (1,)]).packages == 2
