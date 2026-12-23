"""Inject failures into the real engine (real demand, registry model) and record what callers get.

    python -m mfe.serving.failures

Redis and Kafka failures use the project's own containers (compose project ``mfe``): Redis is
paused with CLIENT PAUSE and then stopped, Kafka is stopped; both are started again afterwards.
When a container is not running the failure is simulated in process and labelled so.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import time

import numpy as np
import pandas as pd

from mfe import PROJECT_ROOT
from mfe.config import PROCESSED, REPORTS
from mfe.mlops import registry
from mfe.serving.engine import SLO, Engine
from mfe.serving.store import GuardedStore, MemoryStore, RedisStore, StoreError

ZONES = [161, 132, 79, 1, 230]
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:16379/0")
KAFKA = os.environ.get("KAFKA_BOOTSTRAP", "localhost:19092")
RESULTS: list[dict] = []


def container(service: str) -> str | None:
    """Name of this project's running container for a service (never another project's)."""
    r = subprocess.run(["docker", "ps", "--filter", "label=com.docker.compose.project=mfe", "--filter",
                        f"label=com.docker.compose.service={service}", "--format", "{{.Names}}"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None


def docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=90)


def ask(e: Engine) -> dict:
    """Forecast five zones and time each call."""
    ms, src, valid, reason = [], [], True, None
    for z in ZONES:
        t0 = time.perf_counter()
        f = e.forecast(z, [1, 2, 3, 4, 5, 6])
        ms.append(1000 * (time.perf_counter() - t0))
        src.append(f.source)
        reason = f.reason or reason
        valid &= bool(np.isfinite(f.q).all() and (f.q >= 0).all())
    return {"sources": sorted(set(src)), "valid_forecasts": valid, "slowest_call_ms": round(max(ms), 1),
            "median_call_ms": round(float(np.median(ms)), 1), "reason": reason}


def record(name: str, injection: str, expect: list[str], during: dict, after: dict, **extra) -> None:
    ok = during["valid_forecasts"] and during["sources"] == expect and after["sources"] == ["model"]
    RESULTS.append({"failure": name, "injection": injection, "passed": bool(ok), "expected_source": expect,
                    "during": during, "after_recovery": after, **extra})
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {during['sources']} in {during['slowest_call_ms']} ms, "
          f"then {after['sources']}", flush=True)


def fresh(store) -> Engine:
    e = Engine(store=store, state_dir=PROJECT_ROOT / ".tmp" / "failures")
    r = e.refresh()
    assert r["ok"] and r["store_error"] is None and e.bundle is not None, (r, e.model_error)
    return e


def slow_store() -> None:
    fs = SLO["feature_store"]
    name = container("redis")
    if name:
        e = fresh(GuardedStore(RedisStore(REDIS_URL, fs["timeout_ms"] / 1000), retry_after_s=0.5))
        docker("exec", name, "redis-cli", "CLIENT", "PAUSE", "3000", "ALL")
        during, how = ask(e), "real: CLIENT PAUSE 3000 on the project's Redis container"
        time.sleep(4)
    else:
        class Slow(MemoryStore):
            delay = 0.0

            def get_online_features(self, zone_id):
                time.sleep(self.delay)
                if self.delay:
                    raise StoreError("deadline exceeded")
                return super().get_online_features(zone_id)

        e = fresh(GuardedStore(Slow(), retry_after_s=0.5))
        e.store.store.delay = fs["timeout_ms"] / 1000
        during, how = ask(e), "simulated: in-process store that sleeps past its deadline"
        e.store.store.delay = 0.0
        time.sleep(0.6)
    record("feature store delayed", how, ["last_good"], during, ask(e), timeout_ms=fs["timeout_ms"])


def redis_down() -> None:
    fs = SLO["feature_store"]
    name = container("redis")
    if name:
        e = fresh(GuardedStore(RedisStore(REDIS_URL, fs["timeout_ms"] / 1000), retry_after_s=0.5))
        docker("stop", "-t", "2", name)
        try:
            during = ask(e)
        finally:
            docker("start", name)
        how = "real: Redis container stopped, then started"
        for _ in range(40):                        # Redis comes back empty, so features are rebuilt
            time.sleep(0.5)
            if e.refresh()["store_error"] is None:
                break
    else:
        s = socket.create_server(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        e = fresh(GuardedStore(MemoryStore(), retry_after_s=0.5))
        good, e.store.store = e.store.store, RedisStore(f"redis://127.0.0.1:{port}/0")
        during, how = ask(e), "simulated: connection refused on a closed port"
        e.store.store = good
        time.sleep(0.6)
    record("feature store down", how, ["last_good"], during, ask(e))


def corrupt_weather() -> None:
    e = fresh(GuardedStore(MemoryStore()))
    now = e.origin
    e.refresh(now - pd.Timedelta(hours=1))
    bad = pd.DataFrame({"temp_c": [21.0] * 24, "precipitation": 0.0, "snowfall": 0.0, "wind_kmh": 9.0})
    cases = {"temperature 900 C": bad.assign(temp_c=900.0), "all missing": bad.assign(precipitation=np.nan),
             "text in wind": bad.assign(wind_kmh="err"), "column dropped": bad.drop(columns="snowfall")}
    errors = {k: e.refresh(now, w).get("error") for k, w in cases.items()}
    during = ask(e)
    # Horizon 1..6 from now is covered by the forecast made one hour earlier.
    e.refresh(now)
    record("corrupt weather feed", "simulated: four corrupt payloads sent to refresh", ["last_good"], during,
           ask(e), rejected=errors, all_rejected=all(errors.values()))


def missing_model() -> None:
    e = fresh(GuardedStore(MemoryStore()))
    real = registry.REGISTRY
    broken = PROJECT_ROOT / ".tmp" / "failures" / "registry"
    shutil.rmtree(broken, ignore_errors=True)
    v = registry.stages()["production"]
    shutil.copytree(real / v, broken / v, ignore=shutil.ignore_patterns("*.parquet"))
    shutil.copy(real / "stages.json", broken)
    (broken / v / "q50.txt").unlink()              # damage a copy, never the real registry
    try:
        registry.REGISTRY = broken
        e.load_models()
        during = ask(e)
    finally:
        registry.REGISTRY = real
    e.load_models()
    record("model file missing", "real file removal, on a copy of the registry", ["last_good"], during, ask(e))


def nothing_left() -> None:
    e = fresh(GuardedStore(MemoryStore(), retry_after_s=0.1))
    good, lg = e.store.store._d, e._last_good
    e.store.store._d, e._last_good = {}, None
    during = ask(e)
    e.store.store._d, e._last_good = good, lg
    time.sleep(0.2)
    record("store empty and no saved forecast", "simulated in process", ["seasonal_naive"], during, ask(e))


def _kafka_reachable() -> bool:
    """Ask the broker for its topics. Only Kafka's own errors count as "unreachable"."""
    from kafka import KafkaConsumer
    from kafka.errors import KafkaError

    try:
        c = KafkaConsumer(bootstrap_servers=KAFKA, request_timeout_ms=4000, consumer_timeout_ms=1000)
        try:
            c.topics()
        finally:
            c.close()
        return True
    except KafkaError:
        return False


def kafka_down() -> None:
    """Corrections stop arriving. The API keeps serving and drops them once they are too old."""
    e = fresh(GuardedStore(MemoryStore()))
    live = PROCESSED / "live" / "corrections.json"
    raw = json.loads(live.read_text()) if live.exists() else None
    factors = raw["factors"] if raw else {str(z): 1.2 for z in ZONES}
    f = e.state_dir / "corrections.json"

    def put(age_h: float) -> None:
        f.write_text(json.dumps({"as_of": (e.origin + pd.Timedelta(hours=age_h)).isoformat(),
                                 "factors": factors}))
        e._corr_checked = -10

    put(0)
    active_before = e.corrections_active()
    name = container("kafka")
    t0 = time.time()
    if name:
        assert _kafka_reachable(), "broker should be up before the test"
        docker("stop", "-t", "5", name)
        try:
            reachable = _kafka_reachable()
            during = ask(e)
            put(-30)                               # no new corrections: the last ones age out
            expired = not e.corrections_active()
            during_expired = ask(e)
        finally:
            docker("start", name)
        back = False
        for _ in range(30):
            back = _kafka_reachable()
            if back:
                break
            time.sleep(1)
        how = "real: Kafka container stopped, then started"
    else:
        reachable, back = None, None
        during = ask(e)
        put(-30)
        expired, during_expired = not e.corrections_active(), ask(e)
        how = "simulated: no Kafka container running, corrections simply stop"
    f.unlink()
    record("Kafka stopped", how, ["model"], during, ask(e), corrections_active_before=active_before,
           broker_reachable_while_stopped=reachable, broker_reachable_after_restart=back,
           old_corrections_dropped=expired, forecast_without_corrections=during_expired["sources"],
           corrections_from="streaming consumer output" if raw else "placeholder factors (1.2)",
           seconds=round(time.time() - t0, 1))


TESTS = {"slow_store": slow_store, "redis_down": redis_down, "corrupt_weather": corrupt_weather,
         "missing_model": missing_model, "nothing_left": nothing_left, "kafka_down": kafka_down}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(TESTS))
    names = ap.parse_args().only or list(TESTS)
    f = REPORTS / "failure_tests.json"
    done = {r["id"]: r for r in json.loads(f.read_text())["tests"]} if f.exists() else {}
    for n in names:
        done.pop(n, None)                          # a test that crashes must not keep an old result
        try:
            TESTS[n]()
            done[n] = {"id": n, **RESULTS[-1]}
        finally:
            tests = [done[k] for k in TESTS if k in done]
            f.write_text(json.dumps({
                "passed": sum(r["passed"] for r in tests), "completed": len(tests), "planned": len(TESTS),
                "zones_asked": ZONES, "note": "Calls are in process (no HTTP). 'injection' says which "
                "failures were real.", "tests": tests}, indent=2, default=str))
    print(f"{sum(r['passed'] for r in tests)}/{len(TESTS)} passed")


if __name__ == "__main__":
    main()
