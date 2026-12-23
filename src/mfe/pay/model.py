"""Driver pay model: predict ``driver_pay`` before the trip starts.

Only pre-trip information is used: pickup and dropoff zone, request hour and weekday,
company, and typical distance and time for that zone pair and hour (medians from the three
months before the training window, table ``fct_zone_pair_travel``).

Trained on a sample of July 2026 trips and tested on a sample of August 2026 trips.
Compared with a pay formula, pay = a + b*miles + c*minutes, fitted on the same expected
distance and time. A third row gives the formula the trip's actual distance and time: it is
not available before the trip and is only there as a reference.

    python -m mfe.pay.model --extract   # sample trips from the raw files (once)
    python -m mfe.pay.model
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from mfe.config import MODELS, PROCESSED, RAW, REPORTS, SETTINGS
from mfe.data.tables import load_zones

TRAIN_MONTH, TEST_MONTH = "2026-07", "2026-08"
SAMPLE_PCT = 5
TRAVEL = PROCESSED / "zone_pair_travel.parquet"
CATS = ["pu_zone", "do_zone"]
FEATURES = ["pu_zone", "do_zone", "hour", "dow", "is_uber", "exp_miles", "exp_minutes",
            "exp_mph", "pair_trips", "pu_crz", "do_crz", "pu_airport", "do_airport", "straight_km"]
PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
              num_threads=4, cat_smooth=50)


def extract() -> None:
    """Sample trips (5% Bernoulli, fixed seed) and copy the travel table out of the warehouse."""
    import duckdb

    from mfe.forecast.data import _query

    _query("select * from main.fct_zone_pair_travel").to_parquet(TRAVEL, index=False)
    con = duckdb.connect()
    for m in (TRAIN_MONTH, TEST_MONTH):
        src = (RAW / "fhvhv" / f"fhvhv_tripdata_{m}.parquet").as_posix()
        # Same quality rules as dbt/models/staging/stg_trips.sql.
        df = con.execute(f"""
            select * from (
              select request_datetime as request_ts, PULocationID as pu_zone, DOLocationID as do_zone,
                     (hvfhs_license_num = 'HV0003')::int as is_uber, trip_miles as miles,
                     trip_time / 60.0 as minutes, driver_pay
              from read_parquet('{src}')
              where trip_time > 0 and trip_time <= 6 * 3600 and trip_miles between 0 and 200
                and not (trip_miles > 0.5 and trip_miles / trip_time * 3600 > 90)
                and PULocationID between 1 and 263 and DOLocationID between 1 and 265
                and driver_pay > 0
            ) using sample {SAMPLE_PCT} percent (bernoulli, {SETTINGS.seed})""").df()
        df.to_parquet(PROCESSED / f"pay_trips_{m}.parquet", index=False)
        print(f"{m}: {len(df):,} trips")


class TravelLookup:
    """Expected miles and minutes for (pickup, dropoff, hour), known before the trip."""

    def __init__(self, travel: pd.DataFrame, zones: pd.DataFrame):
        t = travel
        self.exact = t.set_index(["pu_zone", "do_zone", "hour_of_day"])[
            ["median_miles", "median_minutes", "n_trips"]]
        g = t.assign(mi=t.median_miles * t.n_trips, mn=t.median_minutes * t.n_trips).groupby(
            ["pu_zone", "do_zone"])[["mi", "mn", "n_trips"]].sum()
        self.pair = pd.DataFrame({"median_miles": g.mi / g.n_trips, "median_minutes": g.mn / g.n_trips})
        self.xy = zones.set_index("zone_id")[["lat", "lon"]]
        # Last resort for unseen pairs: straight-line distance scaled by typical detour and speed.
        k = self.straight_km(t.pu_zone, t.do_zone)
        ok = k > 1
        self.miles_per_km = float(np.nanmedian(t.median_miles[ok] / k[ok]))
        self.min_per_mile = float(np.nanmedian((t.median_minutes / t.median_miles)[ok]))
        self.default = (float(t.median_miles.median()), float(t.median_minutes.median()))

    def straight_km(self, pu, do) -> np.ndarray:
        a, b = self.xy.reindex(pu).values, self.xy.reindex(do).values
        dy = (a[:, 0] - b[:, 0]) * 111.2
        dx = (a[:, 1] - b[:, 1]) * 111.2 * np.cos(np.radians(40.75))
        return np.hypot(dx, dy)

    def __call__(self, pu, do, hour) -> pd.DataFrame:
        e = self.exact.reindex(pd.MultiIndex.from_arrays([pu, do, hour])).reset_index(drop=True)
        p = self.pair.reindex(pd.MultiIndex.from_arrays([pu, do])).reset_index(drop=True)
        km = self.straight_km(pu, do)
        miles = e.median_miles.fillna(p.median_miles).fillna(
            pd.Series(np.maximum(km, 0.5) * self.miles_per_km)).fillna(self.default[0])
        minutes = e.median_minutes.fillna(p.median_minutes).fillna(
            miles * self.min_per_mile).fillna(self.default[1])
        return pd.DataFrame({"exp_miles": miles, "exp_minutes": minutes,
                             "pair_trips": e.n_trips.fillna(0), "straight_km": km})


def build_features(df: pd.DataFrame, lookup: TravelLookup, zones: pd.DataFrame) -> pd.DataFrame:
    """Pre-trip features only: never reads miles, minutes or driver_pay from ``df``."""
    ts = pd.to_datetime(df.request_ts)
    X = lookup(df.pu_zone.values, df.do_zone.values, ts.dt.hour.values)
    X["pu_zone"], X["do_zone"] = df.pu_zone.values, df.do_zone.values
    X["hour"], X["dow"] = ts.dt.hour.values, ts.dt.dayofweek.values
    X["is_uber"] = df.is_uber.values
    X["exp_mph"] = X.exp_miles / X.exp_minutes * 60
    z = zones.set_index("zone_id")
    for side in ("pu", "do"):
        X[f"{side}_crz"] = z.in_crz.reindex(X[f"{side}_zone"]).fillna(0).values
        X[f"{side}_airport"] = z.is_airport.reindex(X[f"{side}_zone"]).fillna(0).values
    return X[FEATURES]


def _ols(miles, minutes, y):
    A = np.column_stack([np.ones(len(y)), miles, minutes])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def run() -> dict:
    import lightgbm as lgb

    zones = load_zones()
    lookup = TravelLookup(pd.read_parquet(TRAVEL), zones)
    tr = pd.read_parquet(PROCESSED / f"pay_trips_{TRAIN_MONTH}.parquet")
    te = pd.read_parquet(PROCESSED / f"pay_trips_{TEST_MONTH}.parquet")
    Xtr, Xte = build_features(tr, lookup, zones), build_features(te, lookup, zones)
    # Early stopping on the last week of July, never on the test month.
    late = (pd.to_datetime(tr.request_ts) >= pd.Timestamp(TRAIN_MONTH + "-25")).values
    dtr = lgb.Dataset(Xtr[~late], tr.driver_pay[~late], categorical_feature=CATS)
    dva = lgb.Dataset(Xtr[late], tr.driver_pay[late], reference=dtr)
    m = lgb.train(PARAMS, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    y = te.driver_pay.values
    b = _ols(Xtr.exp_miles, Xtr.exp_minutes, tr.driver_pay)
    ba = _ols(tr.miles, tr.minutes, tr.driver_pay)
    preds = {
        "constant_median": np.full(len(y), tr.driver_pay.median()),
        "formula_expected_distance_time": b[0] + b[1] * Xte.exp_miles + b[2] * Xte.exp_minutes,
        "lightgbm_pre_trip": m.predict(Xte),
        "reference_formula_actual_distance_time": ba[0] + ba[1] * te.miles + ba[2] * te.minutes,
    }
    res = {k: {"mae": float(np.abs(y - v).mean()), "median_ae": float(np.median(np.abs(y - v))),
               "wape": float(np.abs(y - v).sum() / y.sum()), "bias": float((v - y).mean())}
           for k, v in preds.items()}
    err = pd.DataFrame({"formula": np.abs(y - preds["formula_expected_distance_time"]),
                        "lightgbm": np.abs(y - preds["lightgbm_pre_trip"]),
                        "trip": np.select([(Xte.pu_airport == 1) | (Xte.do_airport == 1),
                                           (Xte.pu_crz == 1) & (Xte.do_crz == 1)],
                                          ["airport", "within CRZ"], "other").astype(str)})
    f, g = res["formula_expected_distance_time"]["mae"], res["lightgbm_pre_trip"]["mae"]
    out = {"train": {"month": TRAIN_MONTH, "trips": len(tr)}, "test": {"month": TEST_MONTH, "trips": len(te)},
           "sample_pct": SAMPLE_PCT, "mean_pay": float(y.mean()), "trees": m.best_iteration,
           "results": res, "mae_reduction_vs_formula_pct": 100 * (1 - g / f),
           "mae_by_trip_type": err.groupby("trip").agg(n=("formula", "size"), formula=("formula", "mean"),
                                                       lightgbm=("lightgbm", "mean")).to_dict("index")}
    (MODELS / "pay").mkdir(exist_ok=True)
    m.save_model(str(MODELS / "pay" / "pay.txt"))
    (REPORTS / "pay_model.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    if ap.parse_args().extract:
        extract()
    else:
        print(json.dumps(run(), indent=2, default=float))
