"""Rolling-origin backtests for the hourly demand forecast.

Each fold has three consecutive windows:
    train (26 weeks) | calibration (4 weeks) | test (4 weeks)
The model is fitted on train, conformal quantiles come from calibration, and
metrics come from test. The final eight weeks (the holdout) are evaluated
once, at the end, with ``--holdout``.

Fold list (chronological, so special-day conformal scores only flow forward):
  * two folds over Thanksgiving to New Year 2024/25 and two over 2025/26,
    so holiday coverage is measured on real holidays, not a handful of hours;
  * six consecutive folds before the holdout.

    python -m mfe.forecast.backtest            # all folds
    python -m mfe.forecast.backtest --holdout  # final eight weeks, once
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from mfe.config import MODELS, PROCESSED, REPORTS, SETTINGS
from mfe.forecast.conformal import MondrianCQR, hband
from mfe.forecast.data import Panel, holdout_start, load_panel, size_bucket
from mfe.forecast.lgbm import train_on_window
from mfe.forecast.metrics import summarize

PRED_DIR = PROCESSED / "predictions"
TRAIN_WEEKS, CAL_WEEKS, FOLD_WEEKS = 26, 4, 4
EVAL_ORIGIN_HOURS = (0, 6, 12, 18)


def fold_starts() -> list[tuple[str, pd.Timestamp]]:
    hs = holdout_start()
    folds = [("hol24a", pd.Timestamp("2024-11-17")), ("hol24b", pd.Timestamp("2024-12-15")),
             ("hol25a", pd.Timestamp("2025-11-16")), ("hol25b", pd.Timestamp("2025-12-14"))]
    for k in range(6, 0, -1):
        folds.append((f"roll{7 - k}", hs - pd.Timedelta(weeks=FOLD_WEEKS * k)))
    return folds


def eval_origins(p: Panel, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Origins whose 24-hour window lies in [start, end)."""
    s = p.idx(start) - 1
    e = p.idx(end) - max(p.res.horizons) if end in p.slots else len(p.slots) - max(p.res.horizons)
    t = np.arange(s, e + 1)
    return t[np.isin(p.slots[t].hour, EVAL_ORIGIN_HOURS) | (t == s)]


def predict_window(p: Panel, fb, model, origins: np.ndarray) -> pd.DataFrame:
    t, z, h = fb.grid(origins)
    X = fb.rows(t, z, h)
    P = model.predict(fb, t, z, h, X=X)
    W = p.res.week
    tau = t + h
    train_scale = fb.scale_at(t, z)
    df = pd.DataFrame({
        "origin": p.slots[t], "target": p.slots[tau], "zone_id": p.zone_ids[z], "h": h,
        "y": p.Y[tau, z], "naive": p.Y[tau - W, z],
        "q10_raw": P.q10.values, "q50": P.q50.values, "q90_raw": P.q90.values,
        "s": np.sqrt(train_scale), "scale": train_scale,
        "special": ((X.is_holiday.values == 1) | (X.xmas_period.values == 1)).astype(int),
        "event": (X.events_borough.values > 0).astype(int),
    })
    df["hband"] = hband(h)
    return df


def mase_scales(p: Panel, end: int, weeks: int = TRAIN_WEEKS) -> np.ndarray:
    """Per-zone MAE of the weekly seasonal naive inside the training window."""
    W = p.res.week
    Y = p.Y[max(end - weeks * W, W):end]
    prev = p.Y[max(end - weeks * W, W) - W:end - W]
    return np.abs(Y - prev).mean(0)


def run_fold(p: Panel, name: str, test_start: pd.Timestamp, test_end: pd.Timestamp,
             bank: pd.DataFrame | None, rng: np.random.Generator) -> dict:
    t0 = time.time()
    fb = p.builder()
    cal_start = test_start - pd.Timedelta(weeks=CAL_WEEKS)
    train_start = cal_start - pd.Timedelta(weeks=TRAIN_WEEKS)
    zone_idx = np.arange(p.Y.shape[1])
    model = train_on_window(fb, p.idx(train_start), p.idx(cal_start), zone_idx, rng)

    mean_hourly = p.Y[p.idx(train_start):p.idx(cal_start)].mean(0)
    bucket = dict(zip(p.zone_ids, size_bucket(mean_hourly)))
    ms = dict(zip(p.zone_ids, mase_scales(p, p.idx(cal_start))))

    frames = {}
    for part, (a, b) in {"cal": (cal_start, test_start), "test": (test_start, test_end)}.items():
        df = predict_window(p, fb, model, eval_origins(p, a, b))
        df["size_bucket"] = df.zone_id.map(bucket)
        df["mase_scale"] = df.zone_id.map(ms)
        frames[part] = df
    cal, test = frames["cal"], frames["test"]
    for d in (cal, test):
        d["q10"], d["q90"] = d.q10_raw, d.q90_raw
    cqr = MondrianCQR(alpha=1 - SETTINGS.forecast.coverage_target).fit(cal, bank)
    test = cqr.apply(test)
    test["fold"] = name
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["fold", "origin", "target", "zone_id", "h", "y", "naive", "q10_raw", "q50", "q90_raw",
            "q10", "q90", "s", "scale", "special", "event", "hband", "size_bucket", "mase_scale"]
    test[keep].to_parquet(PRED_DIR / f"lgbm_{name}.parquet", index=False)
    if name == "holdout":
        model.save(MODELS / "lgbm_holdout")
        cqr.table().to_csv(MODELS / "lgbm_holdout" / "conformal.csv", index=False)
    # Out-of-sample special-day scores for later folds' calibration.
    new_bank = test[test.special == 1].assign(q10=lambda d: d.q10_raw, q90=lambda d: d.q90_raw)
    print(f"[{name}] test {test_start.date()}..{test_end.date()} rows={len(test):,} "
          f"wape lgbm={np.abs(test.y - test.q50).sum() / test.y.sum():.4f} "
          f"naive={np.abs(test.y - test.naive).sum() / test.y.sum():.4f} "
          f"cov80={((test.y >= test.q10) & (test.y <= test.q90)).mean():.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return {"bank": new_bank[["y", "q10", "q90", "s", "size_bucket", "hband"]],
            "importance": model.feature_importance()}


def report(names: list[str], tag: str) -> dict:
    df = pd.concat([pd.read_parquet(PRED_DIR / f"lgbm_{n}.parquet") for n in names])
    naive = df.assign(q50=df.naive)[["y", "q50", "mase_scale"]]
    raw = df.assign(q10=df.q10_raw, q90=df.q90_raw)
    out = {
        "rows": len(df),
        "overall": {
            "seasonal_naive": summarize(naive).iloc[0].to_dict(),
            "lgbm_uncalibrated": summarize(raw).iloc[0].to_dict(),
            "lgbm_conformal": summarize(df).iloc[0].to_dict(),
        },
    }
    tables = {}
    for by in (["h"], ["size_bucket"], ["special"], ["event"], ["fold"]):
        a = summarize(df, by).add_prefix("cal_").rename(columns={f"cal_{by[0]}": by[0]})
        b = summarize(raw, by)[[by[0], "coverage80", "pinball"]].rename(
            columns={"coverage80": "raw_coverage80", "pinball": "raw_pinball"})
        c = summarize(naive, by)[[by[0], "wape", "mase"]].rename(
            columns={"wape": "naive_wape", "mase": "naive_mase"})
        tables["_".join(by)] = a.merge(b, on=by).merge(c, on=by)
    # Coverage per zone: how many zones are far from 80%?
    zc = df.groupby(["zone_id", "size_bucket"]).apply(
        lambda g: ((g.y >= g.q10) & (g.y <= g.q90)).mean()).rename("cov").reset_index()
    tables["zone_coverage"] = zc.groupby("size_bucket").cov.describe(
        percentiles=[0.1, 0.5, 0.9]).reset_index()
    out["by"] = {k: v.to_dict(orient="records") for k, v in tables.items()}
    o = out["overall"]
    out["headline"] = {
        "wape_naive": o["seasonal_naive"]["wape"], "wape_lgbm": o["lgbm_conformal"]["wape"],
        "wape_reduction_pct": 100 * (1 - o["lgbm_conformal"]["wape"] / o["seasonal_naive"]["wape"]),
        "coverage80_uncalibrated": o["lgbm_uncalibrated"]["coverage80"],
        "coverage80_conformal": o["lgbm_conformal"]["coverage80"],
        "coverage80_special_days": next(r["cal_coverage80"] for r in out["by"]["special"]
                                        if r["special"] == 1) if (df.special == 1).any() else None,
    }
    (REPORTS / f"forecast_{tag}.json").write_text(json.dumps(out, indent=2, default=float))
    for k, v in tables.items():
        v.to_csv(REPORTS / f"forecast_{tag}_{k}.csv", index=False)
    print(json.dumps(out["headline"], indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    p = load_panel("hourly")
    rng = np.random.default_rng(SETTINGS.seed)
    bank = None
    folds = fold_starts()
    names = []
    for name, start in folds:
        if a.only and name not in a.only:
            continue
        r = run_fold(p, name, start, start + pd.Timedelta(weeks=FOLD_WEEKS), bank, rng)
        bank = r["bank"] if bank is None else pd.concat([bank, r["bank"]])
        names.append(name)
        r["importance"].to_csv(REPORTS / f"lgbm_importance_{name}.csv")
    if names:
        report(names, "backtest")
    if a.holdout:
        if bank is None:  # rebuild the special-day bank from saved fold predictions
            parts = [pd.read_parquet(PRED_DIR / f"lgbm_{n}.parquet") for n, _ in folds]
            bank = pd.concat(parts).query("special == 1").assign(
                q10=lambda d: d.q10_raw, q90=lambda d: d.q90_raw)
        hs = holdout_start()
        run_fold(p, "holdout", hs, p.slots[-1] + pd.Timedelta(hours=1), bank, rng)
        report(["holdout"], "holdout")


if __name__ == "__main__":
    main()
