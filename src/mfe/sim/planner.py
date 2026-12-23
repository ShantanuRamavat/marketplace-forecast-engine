"""Turn a demand forecast into scheduled drivers per hour.

The same rule serves every forecast, so results differ only through the forecast:

    N* = argmin over N of the mean over demand scenarios D of
         wage * N + spot_cost * max(D - N * packages_per_driver_hour, 0)

A point forecast is one scenario. A distribution forecast gives many, drawn zone by zone from
its quantiles with a shared factor, because zones in one area miss in the same direction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z90 = 1.2816
N_SCENARIOS = 400


@dataclass(frozen=True)
class PlanParams:
    """Measured by a pilot on calibration days with known demand, never on test days."""

    packages_per_driver_hour: float
    spot_cost: float                  # per package served without a scheduled driver


def staff(scenarios: np.ndarray, wage: float, pp: PlanParams) -> np.ndarray:
    """scenarios: (draws, hours) of order counts -> drivers per hour."""
    n = np.arange(int(np.ceil(scenarios.max() / pp.packages_per_driver_hour)) + 2)
    short = np.maximum(scenarios[:, :, None] - n * pp.packages_per_driver_hour, 0).mean(0)
    return (wage * n + pp.spot_cost * short).argmin(1)


def _split_sd(q10, q50, q90):
    return np.maximum((q50 - q10) / Z90, 1e-3), np.maximum((q90 - q50) / Z90, 1e-3)


def shared_factor(cal: pd.DataFrame) -> float:
    """Average correlation between zones' standardised forecast errors at the same time."""
    lo, hi = _split_sd(cal.q10, cal.q50, cal.q90)
    e = cal.y - cal.q50
    z = np.clip(np.where(e < 0, e / lo, e / hi), -4, 4)
    m = pd.DataFrame({"t": cal.target.values, "zone": cal.zone_id.values, "z": z}).pivot(
        index="t", columns="zone", values="z").values
    n = m.shape[1]
    ratio = np.nanvar(m.mean(1)) / np.nanvar(m)
    return float(np.clip((n * ratio - 1) / (n - 1), 0, 0.95))


def draw(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray, rho: float, rng: np.random.Generator,
         k: int = N_SCENARIOS) -> np.ndarray:
    """(hours, zones) quantiles -> (k, hours) draws of the area total."""
    H, Z = q50.shape
    z = (np.sqrt(rho) * rng.standard_normal((k, H, 1))
         + np.sqrt(1 - rho) * rng.standard_normal((k, H, Z)))
    lo, hi = _split_sd(q10, q50, q90)
    return np.maximum(q50 + np.where(z < 0, z * lo, z * hi), 0).sum(2)


def naive_quantiles(cal: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Give the seasonal naive its own calibrated band: residual quantiles from the calibration
    window by zone size and horizon band, in units of sqrt(zone scale)."""
    res = cal.assign(r=(cal.y - cal.naive) / cal.s).groupby(["size_bucket", "hband"]).r.quantile(
        [0.1, 0.5, 0.9]).unstack()
    r = res.reindex(pd.MultiIndex.from_frame(df[["size_bucket", "hband"]])).fillna(res.mean())
    q = df.naive.values[:, None] + r.values * df.s.values[:, None]
    return df.assign(q10=np.maximum(q[:, 0], 0), q50=np.maximum(q[:, 1], 0), q90=np.maximum(q[:, 2], 0))
