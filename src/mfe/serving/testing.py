"""Small synthetic engine for tests: random demand, a tiny model, its own registry folder."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mfe.features.spec import HOURLY
from mfe.forecast.conformal import MondrianCQR, hband
from mfe.forecast.data import Panel, size_bucket
from mfe.forecast.lgbm import QuantileLGBM
from mfe.mlops import registry


def tiny_panel(weeks: int = 12, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-02-02", periods=weeks * 168, freq="h")
    base = np.array([0.5, 5.0, 30.0, 120.0])
    Y = rng.poisson(base * (1 + 0.6 * np.sin(2 * np.pi * np.arange(len(slots)) / 24))[:, None])
    zones = pd.DataFrame({"zone_id": [1, 2, 3, 4], "borough": ["Manhattan", "Queens", "Bronx", "Brooklyn"],
                          "is_airport": [0, 1, 0, 0], "in_crz": [1, 0, 0, 0], "area_km2": 1.5})
    return Panel(Y.astype(np.float32), slots, zones, 1 - np.eye(4, dtype=np.float32), HOURLY)


def tiny_bundle(p: Panel, version: str, trees: int = 20) -> None:
    """Train on the panel and save into ``registry.REGISTRY`` (point it at a temp folder first)."""
    fb, rng = p.builder(), np.random.default_rng(0)
    t, z, h = fb.sample(np.arange(fb.min_origin, len(p.slots) - 24), np.arange(4), 2, rng)
    X, y = fb.rows(t, z, h), fb.target(t, z, h)
    m = QuantileLGBM(n_estimators=trees, params={"num_threads": 2, "min_data_in_leaf": 20}).fit(
        X, y / fb.scale_at(t, z))
    bucket = dict(zip(p.zone_ids.tolist(), size_bucket(p.Y.mean(0)).tolist()))
    P = m.predict(fb, t, z, h, X=X)
    cal = pd.DataFrame({"y": y, "q10": P.q10, "q90": P.q90, "s": np.sqrt(fb.scale_at(t, z)),
                        "size_bucket": pd.Series(p.zone_ids[z]).map(bucket), "hband": hband(h), "special": 0})
    registry.save_bundle(version, m, MondrianCQR(min_group=50).fit(cal), {"size_bucket": bucket})

