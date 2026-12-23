"""HTTP API for demand forecasts and pay estimates.

    uvicorn mfe.serving.app:app --port 8000

GET  /forecast?zone_id=161&horizons=1,2,3   calibrated q10/q50/q90 per hour
GET  /pay?pu_zone=161&do_zone=230&hour=18    expected driver pay before the trip
POST /refresh                                rebuild features and forecasts (optional weather, origin)
GET  /health, /metrics

Time is replayed: "now" is the last hour of data before the forecast holdout, or the origin
given to /refresh.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from mfe.config import MODELS, PROCESSED
from mfe.serving.engine import HORIZON, STATE_DIR, Engine

LATENCY = Histogram("mfe_request_latency_seconds", "Request latency", ["route"],
                    buckets=(.002, .005, .01, .02, .03, .05, .075, .1, .25, .5, 1, 2.5))
REQUESTS = Counter("mfe_requests_total", "Requests", ["route", "status"])
SOURCE = Counter("mfe_forecast_source_total", "Forecasts by source", ["source"])
REFRESH = Counter("mfe_refresh_total", "Feature refreshes", ["result"])
STORE_UP = Gauge("mfe_feature_store_up", "1 when the feature store answers in time")
MODEL_UP = Gauge("mfe_model_loaded", "1 when the production model is loaded")
AGE = Gauge("mfe_forecast_age_hours", "Hours between now and the origin of the last good forecast")
CORR = Gauge("mfe_live_corrections_active", "1 when recent streaming corrections are applied")

STATE: dict = {}
_shadow_lock = threading.Lock()


class PayEstimator:
    """Pre-trip pay estimate from the model in models/pay.

    The travel lookup is expanded once into arrays (pickup x dropoff x hour), so a request costs
    an index instead of a table join. Features equal mfe.pay.model.build_features (tested).
    """

    def __init__(self, lookup, zones: pd.DataFrame, model):
        from mfe.pay.model import FEATURES as PAY_FEATURES

        self.model, self.names = model, PAY_FEATURES
        pu, do, hr = (g.ravel() for g in np.meshgrid(np.arange(1, 264), np.arange(1, 266), np.arange(24),
                                                     indexing="ij"))
        t = lookup(pu, do, hr)
        self.travel = t[["exp_miles", "exp_minutes", "pair_trips", "straight_km"]].values.astype(
            np.float64).reshape(263, 265, 24, 4)
        z = zones.set_index("zone_id").reindex(np.arange(1, 266))
        self.crz, self.airport = z.in_crz.fillna(0).values, z.is_airport.fillna(0).values

    @classmethod
    def load(cls) -> "PayEstimator":
        import lightgbm as lgb

        from mfe.data.tables import load_zones
        from mfe.pay.model import TravelLookup

        zones = load_zones()
        lookup = TravelLookup(pd.read_parquet(PROCESSED / "zone_pair_travel.parquet"), zones)
        return cls(lookup, zones, lgb.Booster(model_file=str(MODELS / "pay" / "pay.txt")))

    def features(self, pu: int, do: int, ts: pd.Timestamp, uber: bool) -> dict:
        miles, minutes, n, km = self.travel[pu - 1, do - 1, ts.hour]
        return {"pu_zone": pu, "do_zone": do, "hour": ts.hour, "dow": ts.dayofweek, "is_uber": int(uber),
                "exp_miles": miles, "exp_minutes": minutes, "exp_mph": miles / minutes * 60,
                "pair_trips": n, "pu_crz": self.crz[pu - 1], "do_crz": self.crz[do - 1],
                "pu_airport": self.airport[pu - 1], "do_airport": self.airport[do - 1], "straight_km": km}

    def __call__(self, pu: int, do: int, ts: pd.Timestamp, uber: bool) -> dict:
        f = self.features(pu, do, ts, uber)
        pay = float(self.model.predict(np.array([[f[c] for c in self.names]], float), num_threads=1)[0])
        return {"expected_pay": round(max(pay, 0), 2), "expected_miles": round(f["exp_miles"], 2),
                "expected_minutes": round(f["exp_minutes"], 1), "seen_zone_pair": bool(f["pair_trips"] > 0)}


def startup(engine: Engine | None = None) -> None:
    STATE["engine"] = engine or Engine()
    r = STATE["engine"].refresh()
    REFRESH.labels("ok" if r["ok"] else "rejected").inc()
    try:
        STATE["pay"] = PayEstimator.load()
    except Exception as e:
        STATE["pay"] = None
        STATE["pay_error"] = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "engine" not in STATE:
        startup()
    yield
    STATE.clear()


app = FastAPI(title="Marketplace forecast API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next):
    t0 = time.perf_counter()
    status = 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        return resp
    finally:
        route = request.scope.get("route")
        name = route.path if route else "other"
        LATENCY.labels(name).observe(time.perf_counter() - t0)
        REQUESTS.labels(name, str(status)).inc()


def _horizons(text: str) -> list[int]:
    try:
        hs = sorted({int(x) for x in text.split(",")})
    except ValueError:
        raise HTTPException(422, "horizons must be integers separated by commas")
    if not hs or hs[0] < 1 or hs[-1] > HORIZON:
        raise HTTPException(422, f"horizons must be between 1 and {HORIZON}")
    return hs


def _log_shadow(engine: Engine, zone_id: int, horizons: list[int], live: np.ndarray, version: str) -> None:
    """Score the shadow model after the response is sent; it can never affect a caller."""
    try:
        q = engine.shadow_forecast(zone_id, horizons)
        if q is None:
            return
        row = {"origin": str(engine.origin), "zone_id": zone_id, "h": horizons, "production": version,
               "shadow": engine.shadow.version, "production_q50": np.round(live[:, 1], 3).tolist(),
               "shadow_q50": np.round(q[:, 1], 3).tolist()}
        with _shadow_lock, open(STATE_DIR / "shadow_log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:
        print(f"shadow scoring failed: {e}", flush=True)


@app.get("/forecast")
def forecast(tasks: BackgroundTasks, zone_id: int, horizons: str = Query("1,2,3,4,5,6")):
    e: Engine = STATE["engine"]
    if zone_id not in e.zone_pos:
        raise HTTPException(404, f"unknown zone {zone_id}")
    hs = _horizons(horizons)
    f = e.forecast(zone_id, hs)
    SOURCE.labels(f.source).inc()
    if f.source == "model" and e.shadow is not None and os.environ.get("MFE_SHADOW_LOG", "1") == "1":
        tasks.add_task(_log_shadow, e, zone_id, hs, f.q, f.version)
    age = (e.origin - f.origin) / pd.Timedelta(hours=1) if f.origin is not None else None
    return {"zone_id": zone_id, "now": e.origin.isoformat(), "source": f.source, "stale": f.stale,
            "age_hours": age, "model_version": f.version, "live_corrected": f.corrected, "reason": f.reason,
            "forecast": [{"h": h, "target": t.isoformat(), "q10": round(float(a), 3), "q50": round(float(b), 3),
                          "q90": round(float(c), 3)} for h, t, (a, b, c) in zip(hs, f.targets, f.q)]}


@app.get("/pay")
def pay(pu_zone: int = Query(ge=1, le=263), do_zone: int = Query(ge=1, le=265),
        hour: int | None = Query(None, ge=0, le=23), company: str = Query("uber", pattern="^(uber|lyft)$")):
    if STATE.get("pay") is None:
        raise HTTPException(503, f"pay model unavailable: {STATE.get('pay_error')}")
    ts = STATE["engine"].origin
    if hour is not None:
        ts = ts.normalize() + pd.Timedelta(hours=hour)
    return {"pu_zone": pu_zone, "do_zone": do_zone, "hour": ts.hour,
            **STATE["pay"](pu_zone, do_zone, ts, company == "uber")}


class RefreshBody(BaseModel):
    origin: str | None = None
    weather: list[dict] | None = None        # 24 hourly rows: temp_c, precipitation, snowfall, wind_kmh


@app.post("/refresh")
def refresh(body: RefreshBody | None = None):
    body = body or RefreshBody()
    try:
        r = STATE["engine"].refresh(body.origin, pd.DataFrame(body.weather) if body.weather is not None else None)
    except ValueError as e:
        raise HTTPException(422, str(e))
    REFRESH.labels("ok" if r["ok"] else "rejected").inc()
    return r


@app.get("/health")
def health():
    """200 while forecasts can be served from any source; ``status`` says how good they are."""
    h = STATE["engine"].health()
    return {**h, "pay_model": STATE.get("pay") is not None}


@app.get("/metrics")
def metrics():
    e: Engine = STATE["engine"]
    STORE_UP.set(e.store.healthy)
    MODEL_UP.set(e.bundle is not None)
    CORR.set(e.corrections_active())
    if e._last_good:
        AGE.set((e.origin - e._last_good["origin"]) / pd.Timedelta(hours=1))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
