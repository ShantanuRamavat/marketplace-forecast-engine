"""Split conformal calibration for quantile forecasts (normalized CQR, Mondrian groups).

Score for a calibration row:  max(lo - y, y - hi) / s,   s = sqrt(zone scale)
Calibrated interval:          [lo - q*s, hi + q*s]
where q is the (1 - alpha) conformal quantile of scores within the row's group.

Groups (Mondrian): zone size bucket x horizon band x special day. Groups make
coverage hold per slice, not only on average. Special days (holidays, the
Christmas period) are rare in a four-week calibration window, so their group
draws on a bank of out-of-sample scores from earlier special days, gathered
by earlier backtest folds. Nothing in the bank comes after the calibration
window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_COLS = ["size_bucket", "hband", "special"]


def hband(h: np.ndarray) -> np.ndarray:
    return np.select([h <= 6, h <= 12], ["h01-06", "h07-12"], "h13-24")


def scores(df: pd.DataFrame) -> np.ndarray:
    return np.maximum(df.q10 - df.y, df.y - df.q90) / df.s


def _cq(sc: np.ndarray, alpha: float) -> float:
    n = len(sc)
    if n == 0:
        return np.nan
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(sc)[k - 1])


class MondrianCQR:
    def __init__(self, alpha: float = 0.2, min_group: int = 300):
        self.alpha = alpha
        self.min_group = min_group
        self.q: dict[tuple, float] = {}
        self.q_global = 0.0

    def fit(self, cal: pd.DataFrame, bank: pd.DataFrame | None = None) -> "MondrianCQR":
        cal = cal.assign(score=scores(cal))
        self.q_global = _cq(cal.score.values, self.alpha)
        bank = bank.assign(score=scores(bank)) if bank is not None and len(bank) else None
        for key, g in cal.groupby(GROUP_COLS):
            sc = g.score.values
            if key[2] == 1 and bank is not None:
                b = bank[(bank.size_bucket == key[0]) & (bank.hband == key[1])]
                sc = np.concatenate([sc, b.score.values])
            if len(sc) >= self.min_group:
                self.q[key] = _cq(sc, self.alpha)
        # Special-day groups with no data at all fall back to the bank alone.
        if bank is not None:
            for key, b in bank.groupby(["size_bucket", "hband"]):
                k3 = (key[0], key[1], 1)
                if k3 not in self.q and len(b) >= self.min_group:
                    self.q[k3] = _cq(b.score.values, self.alpha)
        return self

    def qhat(self, df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(*(df[c].values for c in GROUP_COLS)))
        fallback = {}
        out = np.empty(len(df))
        for i, k in enumerate(keys):
            v = self.q.get(k)
            if v is None:  # fall back to the ordinary-day group, then global
                v = fallback.setdefault(k, self.q.get((k[0], k[1], 0), self.q_global))
            out[i] = v
        return out

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        q = self.qhat(df)
        out = df.copy()
        out["q10"] = np.maximum(df.q10 - q * df.s, 0)
        out["q90"] = df.q90 + q * df.s
        return out

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([(*k, v) for k, v in self.q.items()], columns=GROUP_COLS + ["qhat"])
