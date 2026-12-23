import json

import numpy as np
import pandas as pd
import pytest

from mfe.streaming import replay as rp
from mfe.streaming.broker import InProcessBroker, KafkaBroker, get_broker
from mfe.streaming.corrector import LiveCorrector, Params
from mfe.streaming.live import Days, find_shocks, live_forecasts, remaining_wape

ZONES = np.arange(1, 7)
BORO = np.array(["A", "A", "A", "B", "B", "B"])


def test_no_error_means_no_correction():
    c = LiveCorrector(ZONES, BORO)
    f = np.array([1.0, 10, 100, 5, 50, 200])
    for _ in range(5):
        c.update(f, f)
    assert np.allclose(list(c.factors().values()), 1)


def test_shift_is_learned_pooled_and_fades():
    c = LiveCorrector(ZONES, BORO, Params())
    f = np.array([0.5, 100, 400, 0.5, 100, 400])
    for _ in range(6):
        c.update(f * [1.5, 1.5, 1.5, 1, 1, 1], f)
    r = c.factors()
    assert r[3] > 1.4 and abs(r[6] - 1) < 0.05
    assert r[1] > 1.3                       # a tiny zone borrows its borough's signal
    far = c.correct(f, 10) / f
    assert 1 < far[2] < r[3]                # weaker for hours further away


def test_written_file_matches_the_serving_contract(tmp_path):
    c = LiveCorrector(ZONES, BORO)
    c.update(np.ones(6), np.ones(6), as_of=pd.Timestamp("2026-08-01 12:00"))
    c.write(tmp_path / "live" / "corrections.json")
    d = json.loads((tmp_path / "live" / "corrections.json").read_text())
    assert pd.Timestamp(d["as_of"]).hour == 12 and set(d["factors"]) == {str(z) for z in ZONES}


@pytest.fixture
def days():
    rng = np.random.default_rng(0)
    F = np.tile(np.array([5.0, 50, 200, 5, 50, 200]), (10, 17, 1))
    Y = rng.poisson(F).astype(float)
    Y[3, 8:, :3] = rng.poisson(F[3, 8:, :3] * 1.6)      # borough A jumps from hour index 8 on day 3
    return Days(pd.date_range("2026-07-01", periods=10), ZONES, BORO, F, Y)


def test_shock_rule_and_gain(days):
    s = find_shocks(days)
    assert len(s) == 1 and (s.day_index[0], s.borough[0], s.onset[0]) == (3, "A", 8)
    live, morning = remaining_wape(days, live_forecasts(days, Params()), np.array([3]))
    assert live < morning


def test_live_forecast_never_uses_later_hours(days):
    L = live_forecasts(days, Params())
    later = Days(days.days, ZONES, BORO, days.F, days.Y.copy())
    later.Y[:, 6:] = 1e5
    np.testing.assert_array_equal(L[:, :6], live_forecasts(later, Params())[:, :6])


def test_broker_choice(monkeypatch):
    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    assert isinstance(get_broker(), InProcessBroker)
    monkeypatch.setenv("KAFKA_BOOTSTRAP", "localhost:1")
    assert isinstance(get_broker(), KafkaBroker)


def test_consumer_counts_exactly_and_ignores_redelivery(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    day = "2026-07-04"
    df = pd.DataFrame({"zone_id": rng.integers(1, 264, 20_000), "request_ts": pd.Timestamp(day)
                       + pd.to_timedelta(np.sort(rng.integers(0, 86400, 20_000)), unit="s")})
    monkeypatch.setattr(rp, "LIVE_DIR", tmp_path)
    df.to_parquet(rp.day_file(day))
    b = InProcessBroker()
    rp.produce(b, "t", day, 0)

    class Redelivers:                       # every batch arrives twice, as after a consumer restart
        n = b.n

        def consume(self, topic):
            for m in b.consume(topic, timeout_s=0.2, batch=500):
                yield m
                yield m

    closed = []
    r = rp.consume(Redelivers(), "t", lambda h, c: closed.append((h, int(c.sum()))))
    assert r["messages"] == 20_000 and r["redelivered"] > 0
    assert [h for h, _ in closed] == list(range(24)) and sum(c for _, c in closed) == 20_000
    truth = np.zeros((24, 264), int)
    np.add.at(truth, (df.request_ts.dt.hour, df.zone_id), 1)
    np.testing.assert_array_equal(r["counts"], truth)


def test_holdout_days_are_refused():
    with pytest.raises(ValueError):
        rp.extract("2026-09-10")
