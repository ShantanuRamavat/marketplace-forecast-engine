import numpy as np
import pandas as pd
import pytest

from mfe.features.spec import HOURLY, QUARTER, FeatureBuilder


def _panel(res, n_weeks=11, n_zones=6, seed=0):
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-02-02", periods=n_weeks * res.week, freq=res.freq)
    base = np.array([0.2, 2, 8, 20, 60, 200])[:n_zones]
    season = 1 + 0.6 * np.sin(2 * np.pi * np.arange(len(slots)) / res.day)
    Y = rng.poisson(base * season[:, None]).astype(np.float32)
    zones = pd.DataFrame({
        "zone_id": np.arange(1, n_zones + 1),
        "borough": ["Manhattan", "Queens", "Bronx", "Brooklyn", "Staten Island", "EWR"][:n_zones],
        "is_airport": 0, "in_crz": [1, 0, 0, 0, 0, 0][:n_zones], "area_km2": 1.5,
    })
    A = np.zeros((n_zones, n_zones), np.float32)
    for i in range(n_zones - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    return Y, slots, zones, A


@pytest.fixture(params=[HOURLY, QUARTER], ids=["hourly", "15min"])
def synthetic(request):
    res = request.param
    Y, slots, zones, A = _panel(res)
    return Y, slots, zones, A, res


@pytest.fixture
def make_builder():
    def _make(Y, slots, zones, A, res):
        return FeatureBuilder(Y, slots, zones, A, res)
    return _make
