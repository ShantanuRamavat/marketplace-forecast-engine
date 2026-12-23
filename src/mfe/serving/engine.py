"""Forecast engine behind the API: refresh, predict, correct and fall back.

Refresh (once per hour, or on demand)
    actuals up to the origin + weather forecast -> validated -> feature rows -> online store
    -> forecast for every zone, kept as the "last good" forecast on disk
The refresh can run inside the API or in a separate worker that shares Redis:
    REDIS_URL=redis://localhost:16379/0 python -m mfe.serving.engine
An API container without the raw weather and event files skips its own refresh and serves what
the worker wrote.
Request
    1. features from the store + production model           source = "model"
    2. last good forecast, matched on target hour          source = "last_good", stale
    3. same hour last week                                 source = "seasonal_naive", stale
Live correction factors from the Kafka consumer are applied to 1 and 2 when recent enough.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mfe import PROJECT_ROOT
from mfe.config import PROCESSED
from mfe.features.spec import FEATURES
from mfe.forecast.data import Panel, holdout_start, load_panel
from mfe.mlops import registry
from mfe.mlops.context import builder
from mfe.serving.store import GuardedStore, MemoryStore, RedisStore, StoreError

SLO = yaml.safe_load((PROJECT_ROOT / "configs" / "slo.yaml").read_text())
STATE_DIR = Path(os.environ.get("MFE_STATE_DIR", PROCESSED / "live"))
HISTORY_WEEKS = 9
HORIZON = 24
# Physical limits for New York City; anything outside is a broken feed, not weather.
WEATHER_LIMITS = {"temp_c": (-35.0, 45.0), "precipitation": (0.0, 150.0), "snowfall": (0.0, 40.0),
                  "wind_kmh": (0.0, 220.0)}


class WeatherError(ValueError):
    pass


def validate_weather(w: pd.DataFrame) -> None:
    for c, (lo, hi) in WEATHER_LIMITS.items():
        if c not in w:
            raise WeatherError(f"{c} is missing")
        v = pd.to_numeric(w[c], errors="coerce").values
        if not np.isfinite(v).all():
            raise WeatherError(f"{c} has {int((~np.isfinite(v)).sum())} missing or non-numeric values")
        if (v < lo).any() or (v > hi).any():
            raise WeatherError(f"{c} outside [{lo}, {hi}]: {v.min():.1f} to {v.max():.1f}")
    if w["temp_c"].astype(float).diff().abs().max() > 20:
        raise WeatherError("temperature jumps more than 20 C in one hour")


@dataclass
class Forecast:
    source: str
    targets: list[pd.Timestamp]
    q: np.ndarray                 # (n, 3): q10, q50, q90
    origin: pd.Timestamp | None   # origin of the forecast actually used
    version: str | None
    reason: str | None = None
    corrected: bool = False

    @property
    def stale(self) -> bool:
        return self.source != "model"


class Engine:
    def __init__(self, panel: Panel | None = None, store=None, state_dir: Path = STATE_DIR):
        p = panel or load_panel("hourly")
        end = p.idx(holdout_start()) if holdout_start() in p.slots else len(p.slots)
        self.panel = Panel(p.Y[:end], p.slots[:end], p.zones, p.adjacency, p.res)   # never the holdout
        self.zone_pos = {int(z): i for i, z in enumerate(self.panel.zone_ids)}
        self.state_dir = Path(state_dir)
        self.store = store or self._default_store()
        self.origin = self.panel.slots[-1]
        self.bundle = self.shadow = None
        self.model_error: str | None = None
        self.refresh_error: str | None = None
        self.reads_only = False                  # inputs not available here: a worker refreshes
        self.refresh_at: float | None = None
        self._last_good: dict | None = self._read_last_good()
        self._corr: dict = {}
        self._corr_checked = 0.0
        self._lock = threading.Lock()
        self.load_models()

    @staticmethod
    def _default_store() -> GuardedStore:
        fs = SLO["feature_store"]
        url, timeout = os.environ.get("REDIS_URL"), fs["timeout_ms"] / 1000
        if url:
            r = RedisStore(url, timeout)
            try:
                r.ping()
                return GuardedStore(r, timeout, fs["retry_after_s"])
            except StoreError as e:
                print(f"feature store: {e}; using process memory", flush=True)
        return GuardedStore(MemoryStore(), timeout, fs["retry_after_s"])

    def load_models(self) -> None:
        s = registry.stages()
        try:
            if not s["production"]:
                raise FileNotFoundError("no production version in the registry")
            self.bundle, self.model_error = registry.load_bundle(s["production"]), None
        except Exception as e:  # a broken registry must not stop the service
            self.bundle, self.model_error = None, f"{type(e).__name__}: {e}"
        try:
            self.shadow = registry.load_bundle(s["shadow"]) if s["shadow"] else None
        except Exception:
            self.shadow = None

    # ---- refresh -------------------------------------------------------------------------------
    def refresh(self, origin: pd.Timestamp | None = None, weather: pd.DataFrame | None = None) -> dict:
        """Rebuild features and forecasts for ``origin``. On bad input, keep what is being served.

        ``weather`` replaces the forecast feed for the next 24 hours (columns as WEATHER_LIMITS).
        """
        t0 = time.time()
        origin = pd.Timestamp(origin) if origin is not None else self.origin
        if origin not in self.panel.slots:
            raise ValueError(f"no actuals for origin {origin}")
        with self._lock:
            self.origin = origin                     # requests now expect this origin
            try:
                by_zone = self._features(origin, weather)
                self.refresh_error = None
            except WeatherError as e:
                self.refresh_error = f"weather rejected: {e}"
                return {"ok": False, "error": self.refresh_error, "origin": str(origin)}
            except FileNotFoundError as e:
                self.reads_only = True
                return {"ok": False, "error": f"no local feature inputs ({e.filename}); reading the "
                                              "shared store only", "origin": str(origin)}
            store_error = None
            try:
                self.store.materialize(origin, by_zone)
            except StoreError as e:                  # the forecasts below still succeed
                store_error = str(e)
            if self.bundle is not None:
                self._save_last_good(origin, by_zone)
            self.refresh_at = time.time()
        return {"ok": True, "origin": str(origin), "zones": len(by_zone), "store_error": store_error,
                "seconds": round(time.time() - t0, 2)}

    def _features(self, origin: pd.Timestamp, weather: pd.DataFrame | None) -> dict[int, np.ndarray]:
        p, W = self.panel, self.panel.res.week
        i = p.idx(origin)
        lo = max(i + 1 - HISTORY_WEEKS * W, 0)
        slots = pd.date_range(p.slots[lo], origin + pd.Timedelta(hours=HORIZON), freq="h")
        Y = np.zeros((len(slots), p.Y.shape[1]), np.float32)     # future rows stay zero and unread
        Y[: i + 1 - lo] = p.Y[lo:i + 1]
        fb = builder(Panel(Y, slots, p.zones, p.adjacency, p.res))
        t0 = i - lo
        future = np.arange(t0 + 1, t0 + 1 + HORIZON)
        cols = list(WEATHER_LIMITS)
        if weather is not None:
            w = weather.reset_index(drop=True)
            missing = [c for c in cols if c not in w]
            if missing or len(w) != HORIZON:
                raise WeatherError(f"need {HORIZON} rows with {cols}; missing {missing}, rows {len(w)}")
            validate_weather(w)
            fb.ctx.loc[future, cols] = w[cols].astype(float).values
        validate_weather(fb.ctx.loc[future, cols])
        X = fb.rows(*fb.grid(np.array([t0]))).values.astype(np.float32)
        X = X.reshape(p.Y.shape[1], HORIZON, len(FEATURES))
        return {int(z): X[k] for k, z in enumerate(p.zone_ids)}

    def _save_last_good(self, origin: pd.Timestamp, by_zone: dict[int, np.ndarray]) -> None:
        ids = list(by_zone)
        q = self.bundle.predict_array(np.concatenate([by_zone[z] for z in ids]),
                                      np.repeat(ids, HORIZON)).reshape(len(ids), HORIZON, 3)
        self._last_good = {"origin": origin, "version": self.bundle.version,
                           "q": {z: q[k] for k, z in enumerate(ids)}}
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_dir / "last_good.tmp.npz"
            np.savez(tmp, origin=str(origin), version=self.bundle.version, zones=np.array(ids), q=q)
            os.replace(tmp, self.state_dir / "last_good.npz")
        except OSError as e:          # read-only volume: the in-memory copy still works
            print(f"last good forecast not persisted: {e}", flush=True)

    def _read_last_good(self) -> dict | None:
        f = self.state_dir / "last_good.npz"
        if not f.exists():
            return None
        try:
            with np.load(f) as d:
                return {"origin": pd.Timestamp(str(d["origin"])), "version": str(d["version"]),
                        "q": {int(z): x for z, x in zip(d["zones"], d["q"])}}
        except Exception:
            return None

    # ---- requests ------------------------------------------------------------------------------
    def forecast(self, zone_id: int, horizons: list[int]) -> Forecast:
        targets = [self.origin + pd.Timedelta(hours=h) for h in horizons]
        try:
            if self.bundle is None:
                raise StoreError(f"model not loaded: {self.model_error}")
            origin, X = self.store.get_online_features(zone_id)
            if origin != self.origin:
                raise StoreError(self.refresh_error or f"features are from {origin}")
            rows = X[np.asarray(horizons) - 1]
            q = self.bundle.predict_array(rows, np.full(len(rows), zone_id))
            f = Forecast("model", targets, q, origin, self.bundle.version)
        except StoreError as e:
            f = self._fallback(zone_id, targets, str(e))
        return self._correct(zone_id, f)

    def shadow_forecast(self, zone_id: int, horizons: list[int]) -> np.ndarray | None:
        if self.shadow is None:
            return None
        origin, X = self.store.get_online_features(zone_id)
        rows = X[np.asarray(horizons) - 1]
        return self.shadow.predict_array(rows, np.full(len(rows), zone_id))

    def _fallback(self, zone_id: int, targets: list[pd.Timestamp], reason: str) -> Forecast:
        lg = self._last_good
        if lg and zone_id in lg["q"]:
            step = [int((t - lg["origin"]) / pd.Timedelta(hours=1)) - 1 for t in targets]
            if all(0 <= s < HORIZON for s in step):
                return Forecast("last_good", targets, lg["q"][zone_id][step].astype(float), lg["origin"],
                                lg["version"], reason)
        k, W, last = self.zone_pos[zone_id], self.panel.res.week, self.panel.idx(self.origin)
        q = []
        for t in targets:
            i = last + int((t - self.origin) / pd.Timedelta(hours=1)) - W
            v = float(self.panel.Y[i, k])
            # Rough Poisson band: this path has no calibrated interval.
            q.append([max(v - 1.28 * np.sqrt(v + 1), 0), v, v + 1.28 * np.sqrt(v + 1)])
        return Forecast("seasonal_naive", targets, np.array(q), None, None, reason)

    # ---- live corrections ------------------------------------------------------------------------
    def corrections(self) -> dict:
        """{"as_of", "factors"}, re-read at most once a second; {} when absent or unreadable."""
        if time.monotonic() - self._corr_checked > 1.0:
            self._corr_checked = time.monotonic()
            try:
                d = json.loads((self.state_dir / "corrections.json").read_text())
                self._corr = {"as_of": pd.Timestamp(d["as_of"]).tz_localize(None),
                              "factors": {int(k): float(v) for k, v in d["factors"].items()}}
            except FileNotFoundError:
                self._corr = {}
            except Exception:
                pass                                 # half-written file: keep the previous one
        return self._corr

    def corrections_active(self) -> bool:
        c = self.corrections()
        if not c:
            return False
        age = c["as_of"] - self.origin
        return pd.Timedelta(0) <= age <= pd.Timedelta(hours=SLO["freshness"]["corrections_max_age_h"])

    def _correct(self, zone_id: int, f: Forecast) -> Forecast:
        if f.source == "seasonal_naive" or not self.corrections_active():
            return f
        c = self._corr
        k = c["factors"].get(zone_id, 1.0)
        if not np.isfinite(k) or k == 1.0:
            return f
        later = np.array([t > c["as_of"] for t in f.targets])
        if later.any():
            f.q = np.where(later[:, None], f.q * float(np.clip(k, 0.2, 5.0)), f.q)
            f.corrected = True
        return f

    def health(self) -> dict:
        lg = self._last_good
        c = self.corrections()
        problems = [x for x in (self.model_error and f"model: {self.model_error}", self.refresh_error,
                                None if self.store.healthy else f"feature store: {self.store.last_error}") if x]
        return {"status": "degraded" if problems else "ok", "problems": problems, "origin": str(self.origin),
                "model_version": self.bundle.version if self.bundle else None,
                "shadow_version": self.shadow.version if self.shadow else None,
                "feature_store": self.store.name, "refreshed_by": "worker" if self.reads_only else "api",
                "last_good_origin": str(lg["origin"]) if lg else None,
                "corrections": {"as_of": str(c["as_of"]), "active": self.corrections_active()} if c else None}


if __name__ == "__main__":
    e = Engine()
    print(json.dumps({**e.refresh(), "store": e.store.name, "model": e.bundle and e.bundle.version}))
