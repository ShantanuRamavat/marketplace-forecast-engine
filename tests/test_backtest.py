import pandas as pd

from mfe.features.spec import HOURLY
from mfe.forecast.backtest import eval_origins, fold_starts, mase_scales
from mfe.forecast.data import Panel, holdout_start


def _p(synthetic):
    Y, slots, zones, A, _ = synthetic
    return Panel(Y, slots, zones, A, HOURLY)


def test_windows_do_not_overlap(synthetic):
    if synthetic[4] is not HOURLY:
        return
    p = _p(synthetic)
    a, b, end = p.slots[1000], p.slots[1000 + 168], p.slots[-1] + pd.Timedelta(hours=1)
    first, last = eval_origins(p, a, b), eval_origins(p, b, end)
    assert first.min() + 1 == p.idx(a)
    assert first.max() + 24 <= p.idx(b) - 1          # no target reaches the next window
    assert last.max() + 24 <= len(p.slots) - 1       # nor runs past the panel
    assert (mase_scales(p, 1000, weeks=2) >= 0).all()


def test_no_backtest_fold_touches_the_holdout():
    for _, start in fold_starts():
        assert start + pd.Timedelta(weeks=4) <= holdout_start()
