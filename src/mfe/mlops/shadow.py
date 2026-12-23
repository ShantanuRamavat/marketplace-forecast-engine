"""Shadow mode: score candidates beside production on the same unseen weeks, then gate them.

    python -m mfe.mlops.shadow            # writes reports/mlops.json and updates the registry

Window: the four weeks before the holdout. No model or conformal table has seen them.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from mfe.config import REPORTS
from mfe.data.tables import load_zones
from mfe.features.spec import DEMAND_COLS
from mfe.forecast.backtest import eval_origins
from mfe.forecast.conformal import hband
from mfe.forecast.data import holdout_start
from mfe.forecast.metrics import wape
from mfe.mlops import registry
from mfe.mlops.context import builder
from mfe.mlops.gate import evaluate
from mfe.mlops.monitor import drift, retrain_decision
from mfe.mlops.train import panel_before_holdout

SHADOW_WEEKS = 4


def window_features(p, start: pd.Timestamp):
    """Features and actuals for every evaluated origin from ``start`` to the end of the panel."""
    fb = builder(p)
    t, z, h = fb.grid(eval_origins(p, start, p.slots[-1] + pd.Timedelta(hours=1)))
    X = fb.rows(t, z, h)
    zones = load_zones().set_index("zone_id")
    tau = p.slots[t + h]
    info = pd.DataFrame({
        "origin": p.slots[t], "target": tau, "zone_id": p.zone_ids[z], "h": h, "y": fb.target(t, z, h),
        "naive": p.Y[t + h - p.res.week, z], "airport": X.is_airport.astype(int).values,
        "in_crz": zones.in_crz.reindex(p.zone_ids[z]).values, "weekend": (tau.dayofweek >= 5).astype(int),
        "hband": hband(h),
        "special": ((X.is_holiday.values == 1) | (X.xmas_period.values == 1)).astype(int)})
    return X, info


def score(version: str, X: pd.DataFrame, info: pd.DataFrame, buckets: dict, threads: int = 4) -> pd.DataFrame:
    b = registry.load_bundle(version, threads)
    P = b.predict(X, info.zone_id.astype(str).map(b.meta["size_bucket"]).values, info.special.values)
    # Slices use one bucket map for every model, so both sides are compared on the same rows.
    return info.assign(q10=P[:, 0], q50=P[:, 1], q90=P[:, 2], size_bucket=info.zone_id.map(buckets))


def run(production: str = "v1", candidates: tuple[str, ...] = ("v2-damaged", "v2")) -> dict:
    p = panel_before_holdout()
    start = holdout_start() - pd.Timedelta(weeks=SHADOW_WEEKS)
    X, info = window_features(p, start)
    if registry.stages()["production"] is None:
        registry.promote(production, "first production model")
    prod_v = registry.stages()["production"]
    prod_meta = registry.load_bundle(prod_v).meta
    buckets = {int(k): v for k, v in prod_meta["size_bucket"].items()}
    prod = score(prod_v, X, info, buckets)
    out = {"window": [str(info.target.min()), str(info.target.max())], "rows": len(info),
           "production": prod_v, "naive_wape": wape(info.y, info.naive), "gate": {}}
    for v in candidates:
        if v == prod_v:
            continue
        registry.set_shadow(v, "shadow comparison")
        cand = score(v, X, info, buckets)
        g = evaluate(cand, prod)
        g["trained_on"] = {k: registry.load_bundle(v).meta[k] for k in ("train_start", "train_end", "params")}
        g["mean_abs_difference_from_production"] = float(np.abs(cand.q50 - prod.q50).mean())
        out["gate"][v] = g
        if g["passed"]:
            registry.promote(v, "passed the promotion gate")
        else:
            registry.reject(v, "blocked: " + ", ".join(g["failed_checks"][:5]))
    out["stages_after"] = {k: registry.stages()[k] for k in ("production", "shadow", "archived")}

    # Monitoring: is the old production model due for retraining at the end of the window?
    recent = info.target >= info.target.max() - pd.Timedelta(days=14)
    ref = pd.read_parquet(registry.REGISTRY / prod_v / "reference_features.parquet")
    cur = X[recent.values].sample(50_000, random_state=0)
    age = (info.target.max() - pd.Timestamp(prod_meta["train_end"])).days
    psis = drift(ref, cur)
    shifted = cur.copy()
    shifted[["lag0", "lag1", "lag2"]] = shifted[["lag0", "lag1", "lag2"]] * 0.4
    broken = prod[recent.values].assign(y=lambda d: d.y * 1.6)
    zero = {c: 0.0 for c in DEMAND_COLS}
    out["monitoring"] = {
        "real_last_14_days": retrain_decision(age, psis, prod[recent.values]),
        "real_ignoring_age": retrain_decision(0, psis, prod[recent.values]),
        "psi_by_feature": {k: round(v, 4) for k, v in psis.items()},
        "simulated_lag_feed_drops_60pct": retrain_decision(0, drift(ref, shifted), None),
        "simulated_demand_jump_60pct": retrain_decision(0, zero, broken),
    }
    (REPORTS / "mlops.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--production", default="v1")
    ap.add_argument("--candidates", nargs="*", default=["v2-damaged", "v2"])
    a = ap.parse_args()
    r = run(a.production, tuple(a.candidates))
    for v, g in r["gate"].items():
        print(v, "PASSED" if g["passed"] else "BLOCKED", "cand", g["candidate"], "prod", g["production"])
        print("   failed:", g["failed_checks"])
    print(json.dumps({"naive": r["naive_wape"], "stages": r["stages_after"], "monitoring": r["monitoring"]}, indent=1))
