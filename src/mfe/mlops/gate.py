"""Promotion gate: a candidate must match production overall and on every key slice.

An average can improve while one group of zones gets much worse, so a single failing slice
blocks promotion. Thresholds live in configs/gate.yaml.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from mfe import PROJECT_ROOT
from mfe.forecast.metrics import coverage, wape

CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "gate.yaml").read_text())


def _m(g: pd.DataFrame) -> dict:
    return {"n": len(g), "wape": wape(g.y, g.q50), "coverage80": coverage(g.y, g.q10, g.q90)}


def evaluate(cand: pd.DataFrame, prod: pd.DataFrame, cfg: dict = CFG) -> dict:
    """Both frames: same rows in the same order, with y, q10, q50, q90 and the slice columns."""
    assert np.array_equal(cand.y.values, prod.y.values), "candidate and production rows differ"
    checks = []

    def add(name, value, limit, ok):
        checks.append({"check": name, "value": round(float(value), 4), "limit": limit, "passed": bool(ok)})

    def cov(name, c, tol):
        lo, hi = cfg["coverage_target"] - tol, cfg["coverage_target"] + tol
        add(f"coverage {name}", c, f"{lo:.2f}-{hi:.2f}", lo <= c <= hi)

    c, p = _m(cand), _m(prod)
    r = c["wape"] / p["wape"]
    add("wape ratio overall", r, cfg["overall_wape_max_ratio"], r <= cfg["overall_wape_max_ratio"])
    cov("overall", c["coverage80"], cfg["coverage_overall_tol"])
    for col in cfg["slices"]:
        for v, idx in cand.groupby(col, observed=True).indices.items():
            if len(idx) < cfg["min_slice_rows"]:
                continue
            cs, ps = _m(cand.iloc[idx]), _m(prod.iloc[idx])
            r = cs["wape"] / max(ps["wape"], 1e-9)
            add(f"wape ratio {col}={v}", r, cfg["slice_wape_max_ratio"], r <= cfg["slice_wape_max_ratio"])
            cov(f"{col}={v}", cs["coverage80"], cfg["coverage_slice_tol"])
    failed = [x["check"] for x in checks if not x["passed"]]
    return {"passed": not failed, "failed_checks": failed, "candidate": c, "production": p, "checks": checks}
