"""SIMULATED driver acceptance. The trip data has no accept or decline records.

P(accept) = sigmoid(a + b * (multiplier - 1) + context effects), where the multiplier is the
offer divided by the standard pay formula. Used by the pay bandit and by the simulator.
The learner in ``pay/bandit.py`` never sees these parameters or the curved distance term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Acceptance:
    intercept: float = 0.4      # 60% accept the formula pay in a neutral context
    slope: float = 6.0          # +10% pay adds 0.6 to the log-odds
    peak: float = -0.8          # drivers have better options at rush hour
    night: float = -0.4
    short: float = -0.7         # very short trips are not worth it
    long_curve: float = -0.015  # long trips strand the driver (curved, unknown to the learner)

    def prob(self, mult, miles, hour):
        miles, hour = np.asarray(miles, float), np.asarray(hour)
        x = (self.intercept + self.slope * (np.asarray(mult) - 1)
             + self.peak * np.isin(hour, (7, 8, 9, 16, 17, 18, 19))
             + self.night * ((hour >= 23) | (hour <= 4))
             + self.short * (miles < 1.5)
             + self.long_curve * np.maximum(miles - 4, 0) ** 2)
        return 1 / (1 + np.exp(-x))
