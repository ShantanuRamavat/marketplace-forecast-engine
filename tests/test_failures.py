"""Every injected failure must still return a forecast, and say it is degraded."""
import shutil
import socket
import threading
import time

import pandas as pd
import pytest

from mfe.mlops import registry
from mfe.serving.engine import Engine
from mfe.serving.store import GuardedStore, MemoryStore, RedisStore, StoreError
from mfe.serving.testing import tiny_bundle, tiny_panel


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny model per file; each test gets its own copy of the registry."""
    root, real = tmp_path_factory.mktemp("trained"), registry.REGISTRY
    p = tiny_panel()
    try:
        registry.REGISTRY = root
        tiny_bundle(p, "a")
    finally:
        registry.REGISTRY = real
    return p, root


@pytest.fixture
def engine(trained, tmp_path, monkeypatch):
    p, root = trained
    shutil.copytree(root, tmp_path / "registry")
    monkeypatch.setattr(registry, "REGISTRY", tmp_path / "registry")
    registry.promote("a", "test")
    e = Engine(p, GuardedStore(MemoryStore(), retry_after_s=0.2), tmp_path / "live")
    e.refresh(p.slots[-10])
    return e


def test_store_down_uses_last_good_then_recovers(engine):
    good = engine.store.store._d
    engine.store.store._d = {}
    f = engine.forecast(4, [1, 2])
    assert f.source == "last_good" and f.stale and "no features" in f.reason
    engine.store.store._d = good
    assert engine.forecast(4, [1]).source == "last_good"      # still inside the skip period
    time.sleep(0.25)
    assert engine.forecast(4, [1]).source == "model"


def test_silent_redis_hits_the_deadline():
    """A server that accepts and never answers: the read must give up in about 30 ms."""
    s = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=lambda: (s.accept(), time.sleep(1)), daemon=True).start()
    g = GuardedStore(RedisStore(f"redis://127.0.0.1:{s.getsockname()[1]}/0", 0.03))
    t0 = time.perf_counter()
    with pytest.raises(StoreError):
        g.get_online_features(1)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    with pytest.raises(StoreError, match="skipped"):
        g.get_online_features(1)
    assert first < 0.25 and time.perf_counter() - t0 < 0.01


def test_corrupt_weather_keeps_last_good_forecast(engine):
    before = engine.forecast(4, [2]).q
    r = engine.refresh(engine.origin + pd.Timedelta(hours=1), pd.DataFrame(
        {"temp_c": [999.0] * 24, "precipitation": 0.0, "snowfall": 0.0, "wind_kmh": 5.0}))
    assert not r["ok"] and "temp_c" in r["error"]
    f = engine.forecast(4, [1])                              # same target hour, one hour later
    assert f.source == "last_good" and "weather rejected" in f.reason
    assert (f.q == before).all()
    assert engine.refresh()["ok"] and engine.forecast(4, [1]).source == "model"


def test_missing_model_uses_persisted_forecast_after_restart(engine, tmp_path):
    p, live = engine.panel, engine.state_dir
    shutil.rmtree(registry.REGISTRY / "a")
    e = Engine(p, GuardedStore(MemoryStore()), live)          # restart with no model
    e.origin = p.slots[-10]
    assert e.forecast(4, [1]).source == "last_good"
    (live / "last_good.npz").unlink()
    e = Engine(p, GuardedStore(MemoryStore()), live)          # and with nothing saved
    f = e.forecast(4, [1, 24])
    assert f.source == "seasonal_naive" and f.q[0, 1] == p.Y[len(p.slots) - 168, 3]
    assert e.health()["status"] == "degraded"


def test_api_without_raw_inputs_serves_the_shared_store(engine, monkeypatch):
    """The container case: a worker filled the store, and this process cannot build features."""
    def missing(*_):
        raise FileNotFoundError(2, "missing", "weather_forecast.parquet")

    monkeypatch.setattr(engine, "_features", missing)
    r = engine.refresh()
    assert not r["ok"] and "shared store" in r["error"]
    assert engine.forecast(4, [1]).source == "model" and engine.health()["status"] == "ok"
    assert engine.health()["refreshed_by"] == "worker"
