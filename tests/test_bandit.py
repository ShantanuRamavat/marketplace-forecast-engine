import numpy as np
import pandas as pd

from mfe.pay.bandit import ARMS, BayesLogit, expected_cost, features, simulate
from mfe.sim.acceptance import Acceptance


def test_batch_updates_recover_known_coefficients():
    rng = np.random.default_rng(0)
    w = np.array([0.3, 1.2, -0.8, 0.0, 0.5, -0.4])
    X = features(rng.choice(ARMS, 20_000), rng.uniform(0.5, 10, 20_000), rng.integers(0, 24, 20_000))
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-X @ w))).astype(float)
    m = BayesLogit(6)
    for i in range(0, len(X), 500):
        m.update(X[i:i + 500], y[i:i + 500])
    assert np.abs(m.mean - w).max() < 0.15


def test_acceptance_rises_with_pay_and_cost_formula():
    p = Acceptance().prob(ARMS, 3.0, 12)
    assert (np.diff(p) > 0).all()
    assert expected_cost(10.0, 0.5, 2.0) == 12.0


def test_oracle_has_no_regret_and_bandit_learns():
    rng = np.random.default_rng(0)
    n = 12_000
    jobs = pd.DataFrame({"miles": rng.uniform(0.5, 10, n), "hour": rng.integers(0, 24, n)})
    jobs["formula_pay"] = 1.7 * jobs.miles + 0.65 * (4 * jobs.miles + 3)
    r = simulate(0, jobs, Acceptance())
    assert np.isclose(r["oracle"]["regret_total"], 0)
    assert all(v["regret_total"] >= -1e-9 for v in r.values())
    c = r["thompson"]["curve"]
    assert c[-1] - c[-20] < 0.5 * c[19]      # late regret grows more slowly than early regret
