import json
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mfe.features.spec import FEATURES
from mfe.forecast.data import Panel
from mfe.mlops import registry
from mfe.mlops.context import COLS, builder
from mfe.serving import app as api
from mfe.serving.engine import Engine, WeatherError, validate_weather
from mfe.serving.store import GuardedStore, MemoryStore, StoreError, decode, encode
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
    e = Engine(p, GuardedStore(MemoryStore()), tmp_path / "live")
    assert e.refresh()["ok"]
    return e


@pytest.fixture
def client(engine, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "STATE_DIR", tmp_path / "live")
    api.STATE.update(engine=engine, pay=None, pay_error="not loaded in this test")
    with TestClient(api.app) as c:
        yield c


def test_store_round_trip():
    X = np.random.rand(24, len(FEATURES)).astype(np.float32)
    o, Y = decode(encode(pd.Timestamp("2026-05-01 03:00"), X))
    assert o == pd.Timestamp("2026-05-01 03:00") and np.array_equal(X, Y)
    with pytest.raises(StoreError):
        MemoryStore().get_online_features(1)


def test_served_features_and_forecast_equal_the_training_path(engine):
    """Online features come from the same builder: compare with an offline build on the full panel."""
    p, i = engine.panel, len(engine.panel.slots) - 40
    engine.refresh(p.slots[i])
    fb = builder(p)
    t, z, h = fb.grid(np.array([i]))
    offline = fb.rows(t, z, h)
    k = z == 2
    _, online = engine.store.get_online_features(3)
    np.testing.assert_allclose(online, offline[k].values.astype(np.float32), rtol=1e-5, atol=1e-5)
    b = engine.bundle
    ref = b.predict(offline[k], np.repeat(b.meta["size_bucket"]["3"], 24), np.zeros(24, int))
    np.testing.assert_allclose(engine.forecast(3, list(range(1, 25))).q, ref, rtol=1e-4, atol=1e-4)


def test_holiday_features_do_not_depend_on_panel_length():
    p = tiny_panel()
    short = Panel(p.Y[-1600:], p.slots[-1600:], p.zones, p.adjacency, p.res)
    a, b = builder(p).ctx.iloc[-1600:], builder(short).ctx
    pd.testing.assert_frame_equal(a[COLS].reset_index(drop=True), b[COLS].reset_index(drop=True))


def test_forecast_endpoint(client):
    r = client.get("/forecast", params={"zone_id": 4, "horizons": "1,24"}).json()
    assert r["source"] == "model" and not r["stale"] and [f["h"] for f in r["forecast"]] == [1, 24]
    assert all(f["q10"] <= f["q50"] <= f["q90"] for f in r["forecast"])
    assert client.get("/forecast", params={"zone_id": 999}).status_code == 404
    assert client.get("/forecast", params={"zone_id": 1, "horizons": "0"}).status_code == 422
    assert client.get("/forecast", params={"zone_id": 1, "horizons": "x"}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/metrics").text
    assert 'mfe_forecast_source_total{source="model"}' in m and "mfe_feature_store_up 1.0" in m
    assert client.get("/pay", params={"pu_zone": 1, "do_zone": 2}).status_code == 503


def test_corrections_scale_later_hours_only_and_expire(engine):
    base = engine.forecast(4, [1, 2, 3]).q
    f = engine.state_dir / "corrections.json"

    def put(as_of):
        f.write_text(json.dumps({"as_of": as_of.isoformat(), "factors": {"4": 1.5}}))
        engine._corr_checked = -10

    put(engine.origin + pd.Timedelta(hours=1))
    got = engine.forecast(4, [1, 2, 3])
    assert got.corrected and np.allclose(got.q[0], base[0]) and np.allclose(got.q[1:], base[1:] * 1.5)
    assert np.allclose(engine.forecast(3, [2]).q, engine.forecast(3, [2]).q)
    put(engine.origin - pd.Timedelta(hours=30))
    assert not engine.forecast(4, [2]).corrected
    f.write_text("{half a fi")
    engine._corr_checked = -10
    assert engine.forecast(4, [2]).source == "model"


def test_shadow_model_is_logged_but_never_returned(client, engine, tmp_path):
    tiny_bundle(engine.panel, "b", trees=2)
    registry.set_shadow("b")
    engine.load_models()
    r = client.get("/forecast", params={"zone_id": 4, "horizons": "1"}).json()
    assert r["model_version"] == "a"
    row = json.loads((tmp_path / "live" / "shadow_log.jsonl").read_text().splitlines()[-1])
    assert row["shadow"] == "b" and row["shadow_q50"] != row["production_q50"]


def test_weather_validation():
    ok = pd.DataFrame({"temp_c": [20.0] * 24, "precipitation": 0.0, "snowfall": 0.0, "wind_kmh": 10.0})
    validate_weather(ok)
    for bad in (ok.assign(temp_c=900.0), ok.assign(precipitation=np.nan), ok.assign(wind_kmh="x"),
                ok.assign(temp_c=[20.0] * 12 + [-20.0] * 12), ok.drop(columns="snowfall")):
        with pytest.raises(WeatherError):
            validate_weather(bad)


def test_feast_definitions_match_the_feature_list():
    import subprocess
    import sys

    from mfe import PROJECT_ROOT

    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "feature_repo" / "generate.py"), "--check"])
    assert r.returncode == 0


def test_pay_arrays_equal_the_training_features():
    from mfe.pay.model import FEATURES as PAY_FEATURES
    from mfe.pay.model import TravelLookup, build_features

    zones = pd.DataFrame({"zone_id": [1, 2, 3], "lat": [40.70, 40.75, 40.80], "lon": [-74.0, -73.98, -73.95],
                          "in_crz": [1, 0, 0], "is_airport": [0, 0, 1]})
    travel = pd.DataFrame({"pu_zone": [1, 1, 2], "do_zone": [2, 2, 1], "hour_of_day": [8, 9, 8],
                           "median_miles": [4.0, 6.0, 4.5], "median_minutes": [20.0, 30.0, 22.0],
                           "n_trips": [10, 30, 10]})
    lookup = TravelLookup(travel, zones)
    est = api.PayEstimator(lookup, zones, model=None)
    trips = pd.DataFrame({"request_ts": pd.to_datetime(["2026-08-03 08:10", "2026-08-08 23:00",
                                                        "2026-08-04 08:00", "2026-08-04 00:00"]),
                          "pu_zone": [1, 1, 3, 1], "do_zone": [2, 2, 1, 265], "is_uber": [1, 0, 1, 1]})
    want = build_features(trips, lookup, zones)
    got = pd.DataFrame([est.features(r.pu_zone, r.do_zone, r.request_ts, r.is_uber)
                        for r in trips.itertuples()])[PAY_FEATURES]
    np.testing.assert_allclose(got.values.astype(float), want.values.astype(float))
