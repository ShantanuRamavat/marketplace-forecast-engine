"""Global LightGBM quantile forecaster (10th, 50th, 90th percentiles).

One model per quantile across all zones and horizons. The target is demand
divided by the zone's recent scale, so a single model serves zones that see
one trip a day and zones that see a thousand an hour.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from mfe.features.spec import CATEGORICAL, FEATURES, FeatureBuilder

PARAMS = dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=14,
              max_bin=255)


class QuantileLGBM:
    def __init__(self, quantiles=(0.1, 0.5, 0.9), n_estimators: int = 500,
                 params: dict | None = None):
        self.quantiles = quantiles
        self.n_estimators = n_estimators
        self.params = {**PARAMS, **(params or {})}
        self.models: dict[float, lgb.Booster] = {}

    def fit(self, X: pd.DataFrame, y_norm: np.ndarray) -> "QuantileLGBM":
        ds = lgb.Dataset(X[FEATURES], y_norm, categorical_feature=CATEGORICAL,
                         free_raw_data=False)
        for q in self.quantiles:
            p = {**self.params, "objective": "quantile", "alpha": q}
            self.models[q] = lgb.train(p, ds, num_boost_round=self.n_estimators)
        return self

    def predict_norm(self, X: pd.DataFrame) -> np.ndarray:
        P = np.column_stack([self.models[q].predict(X[FEATURES], num_threads=self.params["num_threads"])
                             for q in self.quantiles])
        return np.sort(np.maximum(P, 0), axis=1)  # no crossing, no negatives

    def predict(self, fb: FeatureBuilder, t, z, h, X: pd.DataFrame | None = None) -> pd.DataFrame:
        X = fb.rows(t, z, h) if X is None else X
        P = self.predict_norm(X) * fb.scale_at(t, z)[:, None]
        return pd.DataFrame(P, columns=[f"q{int(q * 100)}" for q in self.quantiles])

    def feature_importance(self) -> pd.Series:
        m = self.models[0.5]
        return pd.Series(m.feature_importance("gain"), index=m.feature_name()).sort_values(
            ascending=False)

    def save(self, path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for q, m in self.models.items():
            m.save_model(str(path / f"q{int(q * 100)}.txt"))

    @classmethod
    def load(cls, path) -> "QuantileLGBM":
        obj = cls()
        for q in obj.quantiles:
            obj.models[q] = lgb.Booster(model_file=str(path / f"q{int(q * 100)}.txt"))
        return obj


def train_on_window(fb: FeatureBuilder, start: int, end: int, zone_idx: np.ndarray,
                    rng: np.random.Generator, origin_step: int = 3, k_horizons: int = 3,
                    n_estimators: int = 500, num_threads: int = 14) -> QuantileLGBM:
    """Train on origins in [start, end - max_h], so every target lies before `end`."""
    hmax = max(fb.res.horizons)
    origins = np.arange(max(start, fb.min_origin), end - hmax, origin_step)
    t, z, h = fb.sample(origins, zone_idx, k_horizons, rng)
    X = fb.rows(t, z, h)
    y = fb.target(t, z, h) / fb.scale_at(t, z)
    return QuantileLGBM(n_estimators=n_estimators, params={"num_threads": num_threads}).fit(X, y)
