import numpy as np
import pandas as pd
import pytest

from mfe.features.spec import HOURLY
from mfe.forecast import coldstart as cs
from mfe.forecast.data import Panel


@pytest.fixture(scope="module")
def panel():
    """120 zones whose demand level follows their building density, in two boroughs."""
    rng = np.random.default_rng(0)
    n, T = 120, 14 * 168
    slots = pd.date_range("2026-03-01", periods=T, freq="h")
    dens = rng.uniform(0, 3, n)
    bor = np.where(np.arange(n) % 2, "Queens", "Bronx")
    level = 1.0 + 0.9 * dens + 0.5 * (bor == "Queens") + rng.normal(0, 0.1, n)
    day = 0.6 * np.sin(2 * np.pi * (slots.hour.values - 8) / 24)
    Y = rng.poisson(np.exp(level + day[:, None])).astype(np.float32)
    z = pd.DataFrame({"zone_id": np.arange(1, n + 1), "borough": bor, "is_airport": 0, "in_crz": 0,
                      "area_km2": 1.0, "lat": rng.uniform(40.6, 40.9, n), "lon": rng.uniform(-74, -73.8, n),
                      "bldg_density": np.expm1(dens), "zone_name": "z"})
    for c in ("share_res", "share_com", "share_office", "share_retail", "units_density", "subway_density",
              "km_to_subway", "km_to_midtown"):
        z[c] = rng.uniform(0, 1, n)
    z.loc[0, "is_airport"] = 1
    return Panel(Y, slots, z, np.zeros((n, n), np.float32), HOURLY)


def test_hidden_zones_are_spread_and_never_airports(panel):
    h = cs.pick_hidden(panel.zones, panel.Y.mean(0), 20, seed=3)
    assert len(set(h)) == 20 and 0 not in h
    assert 8 <= (panel.zones.borough.values[h] == "Queens").sum() <= 12


def test_learns_from_covariates_then_from_history(panel):
    h = cs.pick_hidden(panel.zones, panel.Y.mean(0), 20, seed=3)
    s = cs.score(cs.run_split(panel, h, seed=0, n_draws=200)).set_index("days")
    assert s.bayes_wape[0] < 0.7 * s.borough_average_wape[0]
    assert s.bayes_wape[28] < s.bayes_wape[0]
    assert s.bayes_coverage80[28] > 0.7


def test_hidden_data_outside_the_history_is_never_used(panel):
    h = cs.pick_hidden(panel.zones, panel.Y.mean(0), 20, seed=3)
    a = cs.run_split(panel, h, seed=0, n_draws=50)
    Y = panel.Y.copy()
    T0 = len(Y) - cs.TEST_WEEKS * 168
    Y[:T0 - 28 * 24, h] = 999                          # before the longest history
    Y[T0:, h] += 500                                   # the test period itself
    b = cs.run_split(Panel(Y, panel.slots, panel.zones, panel.adjacency, HOURLY), h, seed=0, n_draws=50)
    cols = ["bayes", "q10", "q90", "borough_average", "borough_scaled"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    Y[T0 - 7 * 24:T0, h] = 0                           # the last week may matter, but not at 0 days
    c = cs.run_split(Panel(Y, panel.slots, panel.zones, panel.adjacency, HOURLY), h, seed=0, n_draws=50)
    z = a.days == 0
    pd.testing.assert_frame_equal(a.loc[z, cols], c.loc[z, cols])
    assert not np.allclose(a.loc[a.days == 7, "bayes"], c.loc[a.days == 7, "bayes"])
