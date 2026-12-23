import numpy as np
import pandas as pd
import pytest

from mfe.causal.congestion import (POLICY, START, _simplex_ls, did, event_study, synthetic_control)

EFFECT = -0.08


@pytest.fixture
def world():
    """100 zones, 113 weeks, a CRZ-only season and a known policy effect in the CRZ."""
    rng = np.random.default_rng(0)
    weeks = pd.date_range(START, periods=113, freq="7D")
    treated = np.arange(100) < 30
    zones = pd.DataFrame({"in_crz": treated.astype(int), "crz_border": 0,
                          "zone_name": [f"z{i}" for i in range(100)]}, index=range(100))
    t = np.arange(len(weeks))
    common = 0.05 * np.sin(2 * np.pi * t / 52) + 0.001 * t
    y = 8 + rng.normal(0, 1, 100) + common[:, None] + rng.normal(0, 0.02, (len(t), 100))
    y[:, treated] += 0.10 * np.sin(2 * np.pi * t / 52 + 1)[:, None]
    y[np.ix_(weeks >= POLICY, treated)] += EFFECT
    return pd.DataFrame(y, index=weeks), zones


def test_yoy_did_recovers_effect_despite_treated_only_season(world):
    logy, zones = world
    yoy = (logy - logy.shift(52)).iloc[52:]
    r = did(yoy, zones, POLICY)
    assert abs(r["log_effect"] - EFFECT) < 0.01
    assert r["pct_lo"] < 100 * np.expm1(EFFECT) < r["pct_hi"]
    _, pre = event_study(yoy, zones, None)
    assert pre["p_value"] > 0.01


def test_placebo_is_null_and_level_pretrends_are_flagged(world):
    logy, zones = world
    yoy = (logy - logy.shift(52)).iloc[52:]
    p = did(yoy[yoy.index < POLICY], zones, pd.Timestamp("2024-12-01"))
    assert abs(p["log_effect"]) < 0.02
    _, pre = event_study(logy, zones, None)      # treated-only season breaks parallel trends
    assert pre["p_value"] < 0.001


def test_simplex_weights():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 10))
    w = np.zeros(10)
    w[[2, 5]] = 0.3, 0.7
    got = _simplex_ls(np.stack([X @ w, X @ w]), X)
    assert np.allclose(got, w, atol=1e-3) and np.allclose(got.sum(1), 1)


def test_simplex_respects_excluded_donors():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 10))
    allowed = np.ones((1, 10), bool)
    allowed[0, 5] = False
    got = _simplex_ls(X[:, 5], X, allowed)
    assert got[0, 5] == 0 and np.isclose(got.sum(), 1) and (got >= 0).all()


def test_synthetic_control_finds_effect_without_treated_only_season():
    rng = np.random.default_rng(2)
    weeks = pd.date_range(START, periods=113, freq="7D")
    f = np.cumsum(rng.normal(0, 0.02, (113, 3)), axis=0)
    load = rng.dirichlet(np.ones(3), 80)
    y = 8 + f @ load.T + rng.normal(0, 0.01, (113, 80))
    treated = np.arange(80) < 15
    y[np.ix_(weeks >= POLICY, treated)] += EFFECT
    zones = pd.DataFrame({"in_crz": treated.astype(int), "crz_border": 0,
                          "zone_name": [f"z{i}" for i in range(80)]}, index=range(80))
    r = synthetic_control(pd.DataFrame(y, index=weeks), zones, n_placebo=30)
    assert abs(r["log_effect"] - EFFECT) < 0.02 and r["p_value"] < 0.05
