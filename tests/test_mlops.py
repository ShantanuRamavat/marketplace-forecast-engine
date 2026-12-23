import numpy as np
import pandas as pd
import pytest

from mfe.mlops import registry
from mfe.mlops.gate import CFG, evaluate
from mfe.mlops.monitor import psi, retrain_decision


def frame(n=40_000, seed=0, err=0.2, bad=None):
    rng = np.random.default_rng(seed)
    y = rng.gamma(4, 5, n)
    e = np.random.default_rng(seed + 1 + int(err * 100)).normal(0, err, n) * y
    d = pd.DataFrame({"y": y, "q50": y + e, "airport": (np.arange(n) % 20 == 0).astype(int), "in_crz": 0,
                      "weekend": np.arange(n) % 2, "hband": "h01-06", "size_bucket": "large"})
    if bad:
        d.loc[d.airport == 1, "q50"] *= bad
    w = 1.2816 * err * y
    return d.assign(q10=y + e - w, q90=y + e + w)


def test_better_candidate_passes_and_worse_one_fails():
    prod = frame(err=0.20)
    assert evaluate(frame(err=0.18), prod)["passed"]
    assert "wape ratio overall" in evaluate(frame(err=0.25), prod)["failed_checks"]


def test_one_bad_slice_blocks_even_when_the_average_improves():
    r = evaluate(frame(err=0.15, bad=0.6), frame(err=0.20))
    assert r["candidate"]["wape"] < r["production"]["wape"]
    assert not r["passed"] and r["failed_checks"] == ["wape ratio airport=1"]


def test_gate_requires_identical_rows():
    with pytest.raises(AssertionError):
        evaluate(frame(seed=1), frame(seed=2))


def test_psi_and_retraining_triggers():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20_000), rng.normal(size=20_000)
    assert psi(a, b) < 0.01 < 0.25 < psi(a, b + 1)
    ok = frame()
    assert not retrain_decision(5, {"lag0": 0.01}, ok)["retrain"]
    assert "schedule" in retrain_decision(CFG["retrain"]["max_age_days"] + 1, {"lag0": 0.01}, ok)["reasons"][0]
    assert "drift" in retrain_decision(5, {"lag0": 0.4}, ok)["reasons"][0]
    assert "calibration" in retrain_decision(5, {"lag0": 0.01}, ok.assign(y=ok.y * 2))["reasons"][0]


def test_registry_promote_reject_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY", tmp_path)
    registry.promote("v1", "first")
    registry.set_shadow("v2")
    registry.reject("v2", "worse")
    assert registry.stages()["production"] == "v1" and registry.stages()["shadow"] is None
    registry.set_shadow("v3")
    registry.promote("v3", "better")
    assert registry.stages()["archived"] == ["v1"] and registry.stages()["shadow"] is None
    assert registry.rollback() == "v1"
    assert [h["action"] for h in registry.stages()["history"]][-1] == "rollback"


def test_retraining_waits_for_new_data():
    from mfe.mlops.retrain import new_data_until, next_version

    slots = pd.date_range("2026-01-01", "2026-09-05 23:00", freq="h")
    assert new_data_until(slots, "2026-08-09") is None               # production already used these weeks
    assert new_data_until(slots, "2026-07-12") == pd.Timestamp("2026-08-09")
    assert next_version(["v1", "v2-damaged", "v10", "notes"]) == "v11" and next_version([]) == "v1"
