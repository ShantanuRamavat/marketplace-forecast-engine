"""Decide when to retrain: model age, feature drift (PSI) and interval calibration.

Calendar and weather features move with the season by design, so drift is measured on the
demand features only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mfe.features.spec import DEMAND_COLS
from mfe.forecast.metrics import coverage
from mfe.mlops.gate import CFG


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index over the reference deciles. Above 0.25 is a large shift."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / len(cur)
    r, c = np.maximum(r, 1e-4), np.maximum(c, 1e-4)
    return float(((c - r) * np.log(c / r)).sum())


def drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str] = DEMAND_COLS) -> dict[str, float]:
    return {c: psi(ref[c].values, cur[c].values) for c in cols}


def retrain_decision(age_days: float, psi_by_feature: dict[str, float], recent: pd.DataFrame | None,
                     cfg: dict = CFG["retrain"]) -> dict:
    """``recent`` holds served forecasts with their actuals: y, q10, q90."""
    reasons = []
    if age_days > cfg["max_age_days"]:
        reasons.append(f"schedule: model is {age_days:.0f} days old (limit {cfg['max_age_days']})")
    worst = max(psi_by_feature, key=psi_by_feature.get)
    if psi_by_feature[worst] > cfg["psi_threshold"]:
        reasons.append(f"drift: PSI of {worst} is {psi_by_feature[worst]:.2f} (limit {cfg['psi_threshold']})")
    cov = None
    if recent is not None and len(recent):
        cov = coverage(recent.y, recent.q10, recent.q90)
        if not cfg["coverage_low"] <= cov <= cfg["coverage_high"]:
            reasons.append(f"calibration: 80% interval covers {cov:.1%}")
    return {"retrain": bool(reasons), "reasons": reasons, "max_psi": round(psi_by_feature[worst], 4),
            "max_psi_feature": worst, "coverage80": cov}
