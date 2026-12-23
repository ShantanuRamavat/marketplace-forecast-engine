"""File-based model registry: versioned bundles plus stage pointers.

models/registry/<version>/   q10.txt q50.txt q90.txt conformal.csv meta.json
models/registry/stages.json  {"production": v, "shadow": v, "archived": [...], "history": [...]}

The serving layer reads only the pointers, so a promotion or rollback is one atomic file swap.
MLflow keeps the run history (parameters, metrics); this file decides what is live.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from mfe.config import MODELS
from mfe.features.spec import FEATURES
from mfe.forecast.conformal import GROUP_COLS, hband
from mfe.forecast.lgbm import QuantileLGBM

_H, _LOG_SCALE, _HOLIDAY, _XMAS = (FEATURES.index(c) for c in (
    "h", "log_scale", "is_holiday", "xmas_period"))
REGISTRY = Path(os.environ.get("MFE_REGISTRY", MODELS / "registry"))


@dataclass
class Bundle:
    """Model, conformal table and metadata: everything needed to serve one version."""

    version: str
    model: QuantileLGBM
    conformal: dict[tuple, float]
    meta: dict

    def predict(self, X: pd.DataFrame, bucket: np.ndarray, special: np.ndarray) -> np.ndarray:
        """Calibrated (n, 3) array of q10, q50, q90 in trips. ``X.log_scale`` carries the zone scale."""
        scale = np.exp(X.log_scale.values.astype(float))
        P = self.model.predict_norm(X) * scale[:, None]
        hb = hband(X.h.values)
        q = np.array([self.qhat(b, h, s) for b, h, s in zip(bucket, hb, special)])
        s = np.sqrt(scale)
        lo, hi = np.maximum(P[:, 0] - q * s, 0), P[:, 2] + q * s
        # Calibration can shrink a band; the median must stay inside it.
        return np.column_stack([np.minimum(lo, P[:, 1]), P[:, 1], np.maximum(hi, P[:, 1])])

    def predict_array(self, A: np.ndarray, zone_ids: np.ndarray) -> np.ndarray:
        """Same result as ``predict`` for a plain array in FEATURES order (the serving path)."""
        b = self.meta["size_bucket"]
        P = np.column_stack([self.model.models[q].predict(A, num_threads=1) for q in self.model.quantiles])
        P = np.sort(np.maximum(P, 0), axis=1)
        scale = np.exp(A[:, _LOG_SCALE].astype(float))
        special = (A[:, _HOLIDAY] == 1) | (A[:, _XMAS] == 1)
        hb = hband(A[:, _H])
        q = np.array([self.qhat(b[str(int(z))], h, s) for z, h, s in zip(zone_ids, hb, special)])
        P, s = P * scale[:, None], np.sqrt(scale)
        lo, hi = np.maximum(P[:, 0] - q * s, 0), P[:, 2] + q * s
        return np.column_stack([np.minimum(lo, P[:, 1]), P[:, 1], np.maximum(hi, P[:, 1])])

    def qhat(self, bucket: str, hb: str, special: int) -> float:
        c = self.conformal
        return c.get((bucket, hb, int(special)), c.get((bucket, hb, 0), c["global"]))


def save_bundle(version: str, model: QuantileLGBM, cqr, meta: dict) -> Path:
    path = REGISTRY / version
    model.save(path)
    cqr.table().to_csv(path / "conformal.csv", index=False)
    (path / "meta.json").write_text(json.dumps({**meta, "version": version,
                                                "qhat_global": cqr.q_global}, indent=2, default=float))
    return path


def load_bundle(version: str, num_threads: int = 1) -> Bundle:
    path = REGISTRY / version
    model = QuantileLGBM.load(path)
    model.params["num_threads"] = num_threads
    meta = json.loads((path / "meta.json").read_text())
    t = pd.read_csv(path / "conformal.csv")
    conf = {tuple(r[c] for c in GROUP_COLS): float(r["qhat"]) for _, r in t.iterrows()}
    conf["global"] = float(meta["qhat_global"])
    return Bundle(version, model, conf, meta)


def stages() -> dict:
    f = REGISTRY / "stages.json"
    return json.loads(f.read_text()) if f.exists() else {
        "production": None, "shadow": None, "archived": [], "history": []}


def _write(s: dict) -> None:
    REGISTRY.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY / "stages.json.tmp"
    tmp.write_text(json.dumps(s, indent=2))
    os.replace(tmp, REGISTRY / "stages.json")


def _log(s: dict, action: str, version: str | None, reason: str) -> None:
    s["history"].append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "action": action, "version": version, "reason": reason})


def set_shadow(version: str | None, reason: str = "") -> None:
    s = stages()
    s["shadow"] = version
    _log(s, "shadow", version, reason)
    _write(s)


def promote(version: str, reason: str) -> None:
    s = stages()
    if s["production"] and s["production"] != version:
        s["archived"].append(s["production"])
    s["production"] = version
    if s["shadow"] == version:
        s["shadow"] = None
    _log(s, "promote", version, reason)
    _write(s)


def reject(version: str, reason: str) -> None:
    s = stages()
    if s["shadow"] == version:
        s["shadow"] = None
    _log(s, "reject", version, reason)
    _write(s)


def rollback() -> str:
    """Return to the most recently archived version."""
    s = stages()
    if not s["archived"]:
        raise RuntimeError("nothing to roll back to")
    s["production"] = s["archived"].pop()
    _log(s, "rollback", s["production"], "manual")
    _write(s)
    return s["production"]
