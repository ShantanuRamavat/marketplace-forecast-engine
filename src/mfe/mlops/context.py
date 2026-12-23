"""Feature builder whose holiday distances do not depend on where the panel starts or ends.

``holiday_table`` only knows holidays inside the range it is given, so "days to the next
holiday" is wrong near the edges of a short panel. Training and serving use panels of different
lengths, so both go through this wrapper, which looks 60 days past each edge.
"""
from __future__ import annotations

import pandas as pd

from mfe.features.calendar import holiday_table
from mfe.features.spec import FeatureBuilder
from mfe.forecast.data import Panel

PAD = pd.Timedelta(days=60)
COLS = ["is_holiday", "is_fed_holiday", "xmas_period", "days_to_holiday", "days_from_holiday"]


def builder(p: Panel) -> FeatureBuilder:
    fb = p.builder()
    day = p.slots.normalize()
    hol = holiday_table(str((day[0] - PAD).date()), str((day[-1] + PAD).date())).set_index("date")
    for c in COLS:
        fb.ctx[c] = hol[c].reindex(day).values
    return fb
