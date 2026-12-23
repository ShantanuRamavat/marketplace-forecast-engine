"""Update the rest of the day's forecast from the errors seen so far.

For each zone, compare what arrived with what the morning forecast said, giving recent hours
more weight. A single zone-hour is noisy, so ratios are shrunk: city -> borough -> zone.
The correction fades with lead time, because a surprise now says less about ten hours ahead.

    city    r_c = A_c / F_c
    borough r_b = (A_b + k_b * r_c) / (F_b + k_b)
    zone    r_z = (A_z + k_z * r_b) / (F_z + k_z)
    forecast for lead l  =  morning forecast * r_z ** (strength * fade ** (l - 1))

A and F are decayed sums of actual and forecast trips.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from mfe.config import PROCESSED

LIVE_FILE = PROCESSED / "live" / "corrections.json"
MIN_FACTOR, MAX_FACTOR = 0.2, 5.0


@dataclass(frozen=True)
class Params:
    decay: float = 0.6         # weight kept per hour of age
    k_borough: float = 200.0   # trips' worth of trust in the city ratio
    k_zone: float = 50.0       # trips' worth of trust in the borough ratio
    fade: float = 0.9          # share of the (log) correction kept per extra hour of lead
    strength: float = 1.0


class LiveCorrector:
    """State for one or many days at once: arrays are (..., zones)."""

    def __init__(self, zone_ids, boroughs, params: Params = Params()):
        self.zone_ids = np.asarray(zone_ids)
        self.groups, self.g = np.unique(np.asarray(boroughs), return_inverse=True)
        self.onehot = np.eye(len(self.groups))[self.g]       # zones x boroughs
        self.p = params
        self.reset()

    def reset(self) -> None:
        self.A = self.F = np.zeros(len(self.zone_ids))
        self.as_of = None

    def update(self, actual, forecast, as_of=None) -> None:
        """Feed one completed hour of actual trips and the morning forecast for that hour."""
        self.A = self.p.decay * self.A + np.nan_to_num(np.asarray(actual, float))
        self.F = self.p.decay * self.F + np.nan_to_num(np.asarray(forecast, float))
        self.as_of = as_of

    def ratios(self) -> np.ndarray:
        p, A, F = self.p, self.A, self.F
        rc = (A.sum(-1, keepdims=True) + 1) / (F.sum(-1, keepdims=True) + 1)
        rb = (A @ self.onehot + p.k_borough * rc) / (F @ self.onehot + p.k_borough)
        rz = (A + p.k_zone * rb[..., self.g]) / (F + p.k_zone)
        return np.clip(rz, MIN_FACTOR, MAX_FACTOR)

    def correct(self, forecast, lead) -> np.ndarray:
        """Morning forecast for ``lead`` hours after the last update -> live forecast."""
        return np.asarray(forecast) * self.ratios() ** (self.p.strength * self.p.fade ** (lead - 1))

    def factors(self, lead: int = 1) -> dict[int, float]:
        """Multiplier per zone to apply to the last batch forecast."""
        f = self.ratios() ** (self.p.strength * self.p.fade ** (lead - 1))
        return {int(z): float(v) for z, v in zip(self.zone_ids, f)}

    def write(self, path=LIVE_FILE) -> None:
        """Publish factors for the serving layer. The rename keeps readers from seeing half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"as_of": str(self.as_of), "factors": self.factors(), "params": asdict(self.p)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body))
        tmp.replace(path)
