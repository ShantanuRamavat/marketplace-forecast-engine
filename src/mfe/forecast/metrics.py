"""Forecast metrics: WAPE, MASE, pinball loss, interval coverage."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def mase(y, yhat, scale) -> float:
    """Mean absolute error divided by each zone's in-sample seasonal-naive MAE.

    ``scale`` is the per-row denominator (weekly seasonal naive MAE in training).
    """
    y, yhat, scale = (np.asarray(a, float) for a in (y, yhat, scale))
    ok = scale > 0
    return float(np.mean(np.abs(y - yhat)[ok] / scale[ok]))


def pinball(y, q, alpha: float) -> float:
    y, q = np.asarray(y, float), np.asarray(q, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def summarize(df: pd.DataFrame, by: list[str] | None = None, pred: str = "q50") -> pd.DataFrame:
    """Metric table. df needs y, q10, q50, q90, mase_scale, plus any `by` columns."""
    def _one(g: pd.DataFrame) -> pd.Series:
        out = {"n": len(g), "actual": g.y.sum(), "wape": wape(g.y, g[pred]),
               "mase": mase(g.y, g[pred], g.mase_scale)}
        if {"q10", "q90"} <= set(g.columns):
            out["pinball"] = np.mean([pinball(g.y, g[f"q{a}"], a / 100) for a in (10, 50, 90)])
            out["coverage80"] = coverage(g.y, g.q10, g.q90)
            out["mean_width"] = float((g.q90 - g.q10).mean())
        return pd.Series(out)

    if not by:
        return _one(df).to_frame().T
    return df.groupby(by, observed=True).apply(_one).reset_index()
