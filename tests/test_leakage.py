"""Features at origin t must not move when demand after t changes."""
import numpy as np
import pandas as pd


def test_future_demand_does_not_change_features(synthetic, make_builder):
    Y, slots, zones, A, res = synthetic
    fb = make_builder(Y, slots, zones, A, res)
    rng = np.random.default_rng(1)
    last = len(slots) - max(res.horizons) - 1
    for origin in rng.integers(fb.min_origin, last, size=4):
        t, z, h = fb.grid(np.array([origin]))
        clean = fb.rows(t, z, h)
        Y2 = Y.copy()
        Y2[origin + 1:] = 1e6 + rng.random(Y2[origin + 1:].shape)
        fb2 = make_builder(Y2, slots, zones, A, res)
        pd.testing.assert_frame_equal(clean, fb2.rows(t, z, h))
        np.testing.assert_array_equal(fb.scale_at(t, z), fb2.scale_at(t, z))


def test_the_check_can_fail(synthetic, make_builder):
    """Corrupting demand AT the origin must change features, or the test above proves nothing."""
    Y, slots, zones, A, res = synthetic
    origin = len(slots) - max(res.horizons) - 2
    fb = make_builder(Y, slots, zones, A, res)
    Y2 = Y.copy()
    Y2[origin] += 500
    fb2 = make_builder(Y2, slots, zones, A, res)
    t, z, h = fb.grid(np.array([origin]))
    assert not np.allclose(fb.rows(t, z, h).lag0, fb2.rows(t, z, h).lag0)


def test_target_and_same_slot_last_week(synthetic, make_builder):
    Y, slots, zones, A, res = synthetic
    fb = make_builder(Y, slots, zones, A, res)
    o = fb.min_origin + 5
    t, z, h = fb.grid(np.array([o]))
    X = fb.rows(t, z, h)
    np.testing.assert_array_equal(fb.target(t, z, h), Y[o + h, z])
    np.testing.assert_allclose(X.seas1 * fb.scale_at(t, z), Y[o + h - res.week, z], rtol=1e-4, atol=1e-4)
    assert not X.isna().any().any()
