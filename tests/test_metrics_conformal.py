import numpy as np
import pandas as pd

from mfe.forecast.conformal import MondrianCQR, hband
from mfe.forecast.metrics import coverage, mase, pinball, wape


def test_metrics_by_hand():
    assert wape([10, 0, 10], [8, 1, 10]) == 3 / 20
    assert mase([10, 20], [8, 24], [2, 4]) == 1.0
    assert np.isclose(pinball([10], [8], 0.9), 1.8)
    assert np.isclose(pinball([8], [10], 0.9), 0.2)
    assert coverage([1, 2, 3, 4], [1, 1, 1, 1], [2, 2, 2, 2]) == 0.5


def _frame(rng, n, widen=1.0, special=0):
    scale = rng.choice([0.5, 5, 30, 200], size=n)
    bucket = pd.Series(scale).map({0.5: "tiny", 5: "small", 30: "medium", 200: "large"})
    s = np.sqrt(scale)
    h = rng.integers(1, 25, n)
    y = scale + s * rng.normal(0, 3 * widen, n)
    # The raw band is much too narrow, so calibration has real work to do.
    return pd.DataFrame({"y": y + 50, "q10": scale - 0.5 * s + 50, "q90": scale + 0.5 * s + 50,
                         "s": s, "size_bucket": bucket.values, "hband": hband(h),
                         "special": special})


def test_conformal_reaches_target_per_group():
    rng = np.random.default_rng(0)
    cal, test = _frame(rng, 60_000), _frame(rng, 60_000)
    assert coverage(test.y, test.q10, test.q90) < 0.4
    out = MondrianCQR(alpha=0.2).fit(cal).apply(test)
    for _, g in out.groupby(["size_bucket", "hband"]):
        assert abs(coverage(g.y, g.q10, g.q90) - 0.8) < 0.03


def test_special_day_bank_is_used():
    rng = np.random.default_rng(1)
    cal = _frame(rng, 40_000)
    bank = _frame(rng, 40_000, widen=2.0, special=1)
    test = _frame(rng, 40_000, widen=2.0, special=1)
    without = MondrianCQR(alpha=0.2).fit(cal).apply(test)
    with_bank = MondrianCQR(alpha=0.2).fit(cal, bank).apply(test)
    assert coverage(without.y, without.q10, without.q90) < 0.65
    assert abs(coverage(with_bank.y, with_bank.q10, with_bank.q90) - 0.8) < 0.03
