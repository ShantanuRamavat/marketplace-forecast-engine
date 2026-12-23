"""One retraining cycle: check the live model, train a candidate if needed, gate it, then promote or block it.

    python -m mfe.mlops.retrain              # what a scheduler should call
    python -m mfe.mlops.retrain --check-only # decide, but do not train

The candidate is calibrated up to four weeks before the end of the data. Those last four weeks are
unseen by both models, so the promotion gate compares them fairly. With no newer data than production
was built on, the cycle stops: training again on the same weeks would change nothing.

Every cycle adds one line to ``retrain_log.jsonl`` in the registry folder. The study window is fixed in
config.py, so new months only count after that window is extended and the panels are rebuilt.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd

from mfe.mlops import registry
from mfe.mlops.gate import evaluate
from mfe.mlops.monitor import drift, retrain_decision
from mfe.mlops.shadow import SHADOW_WEEKS, score, window_features
from mfe.mlops.train import panel_before_holdout, train

RECENT = pd.Timedelta(days=14)


def next_version(names: list[str]) -> str:
    used = [int(m.group(1)) for m in (re.match(r"v(\d+)", n) for n in names) if m]
    return f"v{max(used, default=0) + 1}"


def new_data_until(slots: pd.DatetimeIndex, production_calibrated_to: str) -> pd.Timestamp | None:
    """Calibration end for a candidate, or None when production already used these weeks."""
    cal_end = (slots[-1] + pd.Timedelta(hours=1)).normalize() - pd.Timedelta(weeks=SHADOW_WEEKS)
    return cal_end if cal_end > pd.Timestamp(production_calibrated_to) else None


def cycle(check_only: bool = False, threads: int = 2, log_mlflow: bool = True) -> dict:
    live = registry.stages()["production"]
    if live is None:
        raise SystemExit("no production model; run mfe.mlops.shadow first")
    meta = registry.load_bundle(live).meta
    p = panel_before_holdout()
    end = p.slots[-1] + pd.Timedelta(hours=1)
    X, info = window_features(p, end.normalize() - pd.Timedelta(weeks=SHADOW_WEEKS))
    buckets = {int(k): v for k, v in meta["size_bucket"].items()}
    prod = score(live, X, info, buckets, threads)

    recent = (info.target >= info.target.max() - RECENT).values
    ref = pd.read_parquet(registry.REGISTRY / live / "reference_features.parquet")
    cur = X[recent].sample(min(50_000, int(recent.sum())), random_state=0)
    d = retrain_decision((end - pd.Timestamp(meta["train_end"])).days, drift(ref, cur), prod[recent])
    out = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_end": str(end),
           "production": live, "check": d, "candidate": None, "action": "none: model is healthy"}
    cal_end = new_data_until(p.slots, meta["calibration_end"])
    if d["retrain"] and cal_end is None:
        out["action"] = "none: retraining is due, but there is no newer data"
    elif d["retrain"] and check_only:
        out["action"] = "none: retraining is due (check only)"
    elif d["retrain"]:
        v = next_version([q.name for q in registry.REGISTRY.iterdir() if q.is_dir()])
        train(v, cal_end, num_threads=threads, log=log_mlflow)
        registry.set_shadow(v, "scheduled retraining: " + "; ".join(d["reasons"]))
        g = evaluate(score(v, X, info, buckets, threads), prod)
        out["candidate"] = {"version": v, "passed": g["passed"], "failed_checks": g["failed_checks"],
                            "wape": g["candidate"]["wape"], "production_wape": g["production"]["wape"]}
        if g["passed"]:
            registry.promote(v, "passed the promotion gate")
        else:
            registry.reject(v, "blocked: " + ", ".join(g["failed_checks"][:5]))
        out["action"] = f"{'promoted' if g['passed'] else 'blocked'} {v}"
    with (registry.REGISTRY / "retrain_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, default=float) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    print(json.dumps(cycle(a.check_only, a.threads, not a.no_mlflow), indent=2, default=float))
