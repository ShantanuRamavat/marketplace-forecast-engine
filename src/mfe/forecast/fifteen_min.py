"""15-minute demand forecasts for the next two hours (horizons 1..8).

Same feature definitions, model and conformal calibration as the hourly forecast,
at the QUARTER resolution. Baseline: same 15-minute slot last week.
Three rolling folds before the holdout: train 10 weeks | calibrate 2 | test 2.

    python -m mfe.forecast.fifteen_min
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mfe.config import MODELS, REPORTS, SETTINGS
from mfe.forecast.backtest import mase_scales, predict_window
from mfe.forecast.conformal import MondrianCQR
from mfe.forecast.data import holdout_start, load_panel, size_bucket
from mfe.forecast.lgbm import train_on_window
from mfe.forecast.metrics import summarize

TRAIN_WEEKS, CAL_WEEKS, TEST_WEEKS, N_FOLDS = 10, 2, 2, 3
EVAL_STEP = 5      # slots between evaluated origins; coprime with 96, so every clock time is covered
KEEP = ["fold", "origin", "target", "zone_id", "h", "y", "naive", "q10_raw", "q50", "q90_raw", "q10",
        "q90", "special", "event", "size_bucket", "mase_scale"]


def run_fold(k: int, num_threads: int) -> pd.DataFrame:
    t0 = time.time()
    p = load_panel("15min")
    fb = p.builder()
    test_end = holdout_start() - pd.Timedelta(weeks=TEST_WEEKS * k)
    test = test_end - pd.Timedelta(weeks=TEST_WEEKS)
    cal = test - pd.Timedelta(weeks=CAL_WEEKS)
    train = cal - pd.Timedelta(weeks=TRAIN_WEEKS)
    i_train, i_cal, i_test, i_end = (p.idx(x) for x in (train, cal, test, test_end))
    rng = np.random.default_rng([SETTINGS.seed, i_test])
    model = train_on_window(fb, i_train, i_cal, np.arange(p.Y.shape[1]), rng, origin_step=7,
                            k_horizons=2, n_estimators=400, num_threads=num_threads)
    bucket = dict(zip(p.zone_ids, size_bucket(p.Y[i_train:i_cal].mean(0) * 4)))   # per hour
    ms = dict(zip(p.zone_ids, mase_scales(p, i_cal, weeks=TRAIN_WEEKS)))
    parts = []
    for a, b in ((i_cal, i_test), (i_test, i_end)):
        origins = np.arange(a - 1, b - max(p.res.horizons), EVAL_STEP)
        df = predict_window(p, fb, model, origins)
        df["size_bucket"], df["mase_scale"] = df.zone_id.map(bucket), df.zone_id.map(ms)
        parts.append(df.assign(q10=df.q10_raw, q90=df.q90_raw))
    cqr = MondrianCQR(alpha=1 - SETTINGS.forecast.coverage_target).fit(parts[0])
    out = cqr.apply(parts[1]).assign(fold=f"q{N_FOLDS - k}")
    if k == 0:
        model.save(MODELS / "lgbm_15min")
        cqr.table().to_csv(MODELS / "lgbm_15min" / "conformal.csv", index=False)
    print(f"[fold {N_FOLDS - k}] {test.date()}..{test_end.date()} rows={len(out):,} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return out[KEEP]


def run(jobs: int = 3, threads: int | None = None) -> dict:
    threads = threads or max((os.cpu_count() - 2) // jobs, 1)
    with ProcessPoolExecutor(jobs) as ex:
        df = pd.concat(ex.map(run_fold, range(N_FOLDS), [threads] * N_FOLDS))
    naive = df.assign(q50=df.naive)[["y", "q50", "mase_scale", "h", "size_bucket"]]
    raw = df.assign(q10=df.q10_raw, q90=df.q90_raw)
    m, n, r = (summarize(x).iloc[0].to_dict() for x in (df, naive, raw))
    by = {}
    for c in ("h", "size_bucket"):
        t = summarize(df, [c]).merge(summarize(naive, [c])[[c, "wape", "mase"]].rename(
            columns={"wape": "naive_wape", "mase": "naive_mase"}), on=c)
        by[c] = t.to_dict("records")
    out = {"folds": N_FOLDS, "rows": len(df), "lgbm_conformal": m, "same_slot_last_week": n,
           "coverage80_uncalibrated": r["coverage80"],
           "wape_reduction_pct": 100 * (1 - m["wape"] / n["wape"]), "by": by}
    (REPORTS / "forecast_15min.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, help="CPU threads per job; default shares all but two")
    a = ap.parse_args()
    r = run(a.jobs, a.threads)
    print(json.dumps({k: v for k, v in r.items() if k != "by"}, indent=2, default=float))
    print(pd.DataFrame(r["by"]["h"])[["h", "wape", "naive_wape", "coverage80"]].round(4).to_string())
