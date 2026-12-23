"""Train one versioned bundle (LightGBM quantiles + conformal table) into the registry.

    python -m mfe.mlops.train --version v2 --cal-end 2026-08-09

Train on ``weeks`` weeks, calibrate on the 4 weeks after them. All data must end before the
holdout (2026-09-06). Runs are logged to ./mlruns with MLflow;
``--log-only v1 v2`` logs bundles that are already in the registry.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from mfe import PROJECT_ROOT
from mfe.config import SETTINGS
from mfe.forecast.backtest import eval_origins, predict_window
from mfe.forecast.conformal import MondrianCQR
from mfe.forecast.data import Panel, holdout_start, load_panel, size_bucket
from mfe.forecast.lgbm import QuantileLGBM
from mfe.forecast.metrics import summarize
from mfe.mlops.context import builder
from mfe.mlops.registry import REGISTRY, load_bundle, save_bundle

CAL_WEEKS = 4
EXPERIMENT = "hourly-demand"
# Lighter than the research backtest: quick to retrain and to serve.
TREES, LEAVES, ORIGIN_STEP, K_HORIZONS = 250, 63, 7, 2


def panel_before_holdout() -> Panel:
    p = load_panel("hourly")
    n = p.idx(holdout_start())
    return Panel(p.Y[:n], p.slots[:n], p.zones, p.adjacency, p.res)


def train(version: str, cal_end: pd.Timestamp, weeks: int = 26, num_threads: int = 4,
          damage: str | None = None, log: bool = True) -> dict:
    """``damage='airport_units'`` halves the airport targets: a realistic upstream data bug."""
    t0 = time.time()
    p = panel_before_holdout()
    if cal_end > holdout_start():
        raise ValueError("calibration window reaches into the holdout")
    cal = cal_end - pd.Timedelta(weeks=CAL_WEEKS)
    start = cal - pd.Timedelta(weeks=weeks)
    fb = builder(p)
    i0, i1 = p.idx(start), p.idx(cal)
    rng = np.random.default_rng([SETTINGS.seed, i1])
    origins = np.arange(max(i0, fb.min_origin), i1 - max(p.res.horizons), ORIGIN_STEP)
    t, z, h = fb.sample(origins, np.arange(p.Y.shape[1]), K_HORIZONS, rng)
    X = fb.rows(t, z, h)
    y = fb.target(t, z, h) / fb.scale_at(t, z)
    if damage == "airport_units":
        y = np.where(X.is_airport == 1, y * 0.5, y)
    model = QuantileLGBM(n_estimators=TREES, params={"num_threads": num_threads, "num_leaves": LEAVES}).fit(X, y)

    bucket = dict(zip(p.zone_ids.tolist(), size_bucket(p.Y[i0:i1].mean(0)).tolist()))
    c = predict_window(p, fb, model, eval_origins(p, cal, cal_end) if cal_end in p.slots
                       else eval_origins(p, cal, p.slots[-1] + pd.Timedelta(hours=1)))
    c["size_bucket"] = c.zone_id.map(bucket)
    c["mase_scale"] = 1.0
    c = c.assign(q10=c.q10_raw, q90=c.q90_raw)
    cqr = MondrianCQR(alpha=1 - SETTINGS.forecast.coverage_target).fit(c)
    m = summarize(c).iloc[0]
    params = {"weeks": weeks, "trees": TREES, "num_leaves": LEAVES, "origin_step": ORIGIN_STEP, "k_horizons": K_HORIZONS,
              "damage": damage or "none"}
    meta = {"train_start": str(start.date()), "train_end": str(cal.date()),
            "calibration_end": str(cal_end.date()), "rows": len(X), "params": params,
            "size_bucket": bucket, "cal_window_wape": m.wape, "train_seconds": time.time() - t0}
    path = save_bundle(version, model, cqr, meta)
    X.sample(min(50_000, len(X)), random_state=0).to_parquet(path / "reference_features.parquet")
    if log:
        _mlflow(version, params, meta, path)
    print(f"[{version}] {meta['train_start']}..{meta['train_end']} rows={len(X):,} "
          f"cal wape={m.wape:.4f} ({meta['train_seconds']:.0f}s)", flush=True)
    return meta


def _mlflow(version: str, params: dict, meta: dict, path) -> None:
    import mlflow

    # MLflow 3 no longer writes to a plain folder, so runs go to SQLite inside ./mlruns.
    root = PROJECT_ROOT / "mlruns"
    root.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=version):
        mlflow.log_params({**params, "train_start": meta["train_start"], "train_end": meta["train_end"]})
        mlflow.log_metrics({"cal_window_wape": meta["cal_window_wape"], "rows": meta["rows"],
                            "train_seconds": meta["train_seconds"]})
        mlflow.log_artifact(str(path / "conformal.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version")
    ap.add_argument("--cal-end")
    ap.add_argument("--log-only", nargs="*")
    ap.add_argument("--weeks", type=int, default=26)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--damage")
    a = ap.parse_args()
    if a.log_only:
        for v in a.log_only:
            meta = load_bundle(v).meta
            _mlflow(v, meta["params"], meta, REGISTRY / v)
            print("logged", v)
        raise SystemExit
    if not (a.version and a.cal_end):
        ap.error("--version and --cal-end are required")
    train(a.version, pd.Timestamp(a.cal_end), a.weeks, a.threads, a.damage)
