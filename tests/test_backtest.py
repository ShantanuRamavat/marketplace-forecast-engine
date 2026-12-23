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


def test_report_covers_every_slice(tmp_path, monkeypatch):
    import numpy as np

    from mfe.forecast import backtest as bt

    rng = np.random.default_rng(0)
    n = 400
    y = rng.poisson(10, n)
    pd.DataFrame({"fold": "a", "zone_id": rng.integers(1, 5, n), "h": rng.integers(1, 25, n), "y": y,
                  "naive": y + 2, "q10_raw": 8.0, "q50": 10.0, "q90_raw": 12.0, "q10": 6.0, "q90": 14.0,
                  "special": rng.integers(0, 2, n), "event": rng.integers(0, 2, n),
                  "size_bucket": "small(1-10/h)", "mase_scale": 1.0}).to_parquet(tmp_path / "lgbm_a.parquet")
    monkeypatch.setattr(bt, "PRED_DIR", tmp_path)
    monkeypatch.setattr(bt, "REPORTS", tmp_path)
    out = bt.report(["a"], "t")
    assert {"h", "size_bucket", "special", "event", "fold", "zone_coverage"} == set(out["by"])
    assert (pd.read_csv(tmp_path / "forecast_t_h.csv").naive_mase == 2).all()


def test_predicting_in_chunks_changes_nothing(synthetic, make_builder):
    from mfe.forecast.backtest import predict_window
    from mfe.forecast.data import Panel

    Y, slots, zones, A, res = synthetic

    class Model:
        def predict(self, fb, t, z, h, X):
            m = X.select_dtypes("number").fillna(0).sum(axis=1).to_numpy(float)
            return pd.DataFrame({"q10": m - 1, "q50": m, "q90": m + 1})

    p, fb = Panel(Y, slots, zones, A, res), make_builder(Y, slots, zones, A, res)
    origins = range(fb.min_origin, fb.min_origin + 11)
    origins = pd.Index(origins).to_numpy()
    pd.testing.assert_frame_equal(predict_window(p, fb, Model(), origins, chunk=4),
                                  predict_window(p, fb, Model(), origins, chunk=11))
