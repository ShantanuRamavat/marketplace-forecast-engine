"""How much do live updates improve the rest of the day?

Uses the saved out-of-sample LightGBM forecasts made at 06:00 (targets 07:00 to 23:00).
After each hour closes, the remaining hours are corrected (corrector.py) and scored against
the morning forecast left unchanged.

Corrector settings are chosen on the first three rolling folds and scored on the last three.

Shock rule (fixed before looking at the scoring folds):
    a borough-day has a shock when the borough's actual trips differ from the morning forecast
    by 20% or more, in the same direction, for two hours in a row, with at least 100 forecast
    trips in each of those hours. The onset is the first of the two hours.

    python -m mfe.streaming.live
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, REPORTS
from mfe.data.tables import load_zones
from mfe.streaming.corrector import LiveCorrector, Params

PRED = PROCESSED / "predictions"
TUNE, TEST = ("roll1", "roll2", "roll3"), ("roll4", "roll5", "roll6")
ORIGIN_HOUR, HOURS = 6, 17
SHOCK_SIZE, SHOCK_MIN_TRIPS = 0.20, 100
PARAM_FILE = REPORTS / "live_updates_params.json"


@dataclass
class Days:
    days: pd.DatetimeIndex
    zone_ids: np.ndarray
    boroughs: np.ndarray
    F: np.ndarray        # days x hours x zones, morning forecast (median)
    Y: np.ndarray        # actual trips


def load_days(folds: tuple[str, ...] | None, day: str | None = None) -> Days:
    cols = ["origin", "zone_id", "h", "y", "q50"]
    names = folds or [f"roll{i}" for i in range(1, 7)]
    parts = [pd.read_parquet(PRED / f"raw_{f}_test.parquet", columns=cols) for f in names]
    df = pd.concat(parts)
    df = df[(df.origin.dt.hour == ORIGIN_HOUR) & (df.h <= HOURS)]
    if day:
        df = df[df.origin.dt.normalize() == pd.Timestamp(day)]
        if df.empty:
            raise ValueError(f"{day} is not in the rolling folds")
    df = df.sort_values(["origin", "h", "zone_id"])
    zones = np.sort(df.zone_id.unique())
    origins = pd.DatetimeIndex(df.origin.unique())
    shape = (len(origins), HOURS, len(zones))
    b = load_zones().set_index("zone_id").borough.reindex(zones).values
    return Days(origins.normalize(), zones, b, df.q50.values.reshape(shape).astype(float),
                df.y.values.reshape(shape).astype(float))


def live_forecasts(d: Days, p: Params) -> np.ndarray:
    """L[day, k, h, zone]: forecast for hour index h after hours 0..k have closed (NaN for h <= k)."""
    D, H, Z = d.F.shape
    L = np.full((D, H, H, Z), np.nan, dtype=np.float32)
    c = LiveCorrector(d.zone_ids, d.boroughs, p)
    for k in range(H - 1):
        c.update(d.Y[:, k], d.F[:, k])
        for h in range(k + 1, H):
            L[:, k, h] = c.correct(d.F[:, h], h - k)
    return L


def remaining_wape(d: Days, L: np.ndarray, days=slice(None)) -> tuple[float, float]:
    """(live, morning) WAPE over every update time and every hour still to come."""
    Y, F, L = d.Y[days], d.F[days], L[days]
    live = base = tot = 0.0
    for k in range(HOURS - 1):
        y, f = Y[:, k + 1:], F[:, k + 1:]
        live += np.abs(y - L[:, k, k + 1:]).sum()
        base += np.abs(y - f).sum()
        tot += y.sum()
    return live / tot, base / tot


def _tuning_error(d: Days, p: Params) -> float:
    """Total absolute error of the live forecast, updating every second hour (half the work)."""
    F, Y = d.F.astype(np.float32), d.Y.astype(np.float32)
    c, err = LiveCorrector(d.zone_ids, d.boroughs, p), 0.0
    for k in range(HOURS - 1):
        c.update(d.Y[:, k], d.F[:, k])
        if k % 2:
            continue
        log_r = np.log(c.ratios()).astype(np.float32)[:, None]
        power = (p.strength * p.fade ** np.arange(HOURS - 1 - k)).astype(np.float32)[None, :, None]
        err += float(np.abs(Y[:, k + 1:] - F[:, k + 1:] * np.exp(log_r * power)).sum())
    return err


def tune(d: Days) -> Params:
    """Two stages: how to pool and remember errors, then how strongly to act on them."""
    stage1 = [Params(dec, kb, kz, 0.9, 0.7) for dec, kb, kz in
              product((0.4, 0.6, 0.8), (100, 500), (60, 200, 600))]
    a = min(stage1, key=lambda p: _tuning_error(d, p))
    stage2 = [Params(a.decay, a.k_borough, a.k_zone, fade, st) for fade, st in
              product((0.7, 0.8, 0.9, 0.97), (0.0, 0.5, 0.7, 0.85, 1.0))]
    return min(stage2, key=lambda p: _tuning_error(d, p))


def load_params() -> Params:
    return Params(**json.loads(PARAM_FILE.read_text())["params"])


def find_shocks(d: Days) -> pd.DataFrame:
    rows = []
    for b in np.unique(d.boroughs):
        m = d.boroughs == b
        f, y = d.F[:, :, m].sum(-1), d.Y[:, :, m].sum(-1)
        dev = np.where(f >= SHOCK_MIN_TRIPS, y / np.maximum(f, 1) - 1, 0)
        big = np.abs(dev) >= SHOCK_SIZE
        run = big[:, :-1] & big[:, 1:] & (np.sign(dev[:, :-1]) == np.sign(dev[:, 1:]))
        for i in np.flatnonzero(run.any(1)):
            s = int(run[i].argmax())
            rows.append({"day": d.days[i], "day_index": i, "borough": b, "onset": s,
                         "onset_hour": ORIGIN_HOUR + 1 + s, "deviation": float(dev[i, s:s + 2].mean())})
    return pd.DataFrame(rows)


def after_shock(d: Days, L: np.ndarray, shocks: pd.DataFrame, max_lag: int = 6) -> pd.DataFrame:
    """WAPE by hours since onset. The live forecast for an hour uses only hours already closed."""
    out = []
    for lag in range(-3, max_lag + 1):
        e_m = e_l = tot = n = 0.0
        for r in shocks.itertuples():
            h = r.onset + lag
            if not 1 <= h < HOURS:
                continue
            m = d.boroughs == r.borough
            y, f = d.Y[r.day_index, h, m], d.F[r.day_index, h, m]
            e_m += np.abs(y - f).sum()
            e_l += np.abs(y - L[r.day_index, h - 1, h, m]).sum()
            tot += y.sum()
            n += 1
        if n:
            out.append({"hours_since_onset": lag, "borough_days": int(n), "morning_wape": e_m / tot,
                        "live_wape": e_l / tot, "error_cut_pct": 100 * (1 - e_l / e_m)})
    return pd.DataFrame(out)


def score(d: Days, p: Params) -> tuple[dict, pd.DataFrame]:
    L = live_forecasts(d, p)
    shocks = find_shocks(d)
    lags = after_shock(d, L, shocks)
    shock_days = sorted(set(shocks.day_index)) if len(shocks) else []
    normal = np.setdiff1d(np.arange(len(d.days)), shock_days)

    def pair(days):
        a, b = remaining_wape(d, L, days)
        return {"days": len(d.days[days]), "morning_wape": b, "live_wape": a, "error_cut_pct": 100 * (1 - a / b)}

    res = {"all_days": pair(slice(None)), "ordinary_days": pair(normal) if len(normal) else None,
           "days_with_a_shock": pair(np.array(shock_days)) if shock_days else None}
    if len(shocks):
        for name, sel in (("before_onset", lags.hours_since_onset < 0),
                          ("from_2h_after_onset", lags.hours_since_onset >= 2)):
            g = lags[sel]
            w = g.borough_days
            m, v = (g.morning_wape * w).sum() / w.sum(), (g.live_wape * w).sum() / w.sum()
            res[name] = {"morning_wape": m, "live_wape": v, "error_cut_pct": 100 * (1 - v / m)}
        top = shocks.assign(size=shocks.deviation.abs()).sort_values("size", ascending=False)
        res["shocks"] = {"borough_days": len(shocks), "days": len(shock_days),
                         "by_borough": shocks.borough.value_counts().to_dict(),
                         "largest": [{**r, "day": str(r["day"].date())} for r in
                                     top.head(8)[["day", "borough", "onset_hour", "deviation"]].to_dict("records")]}
    return res, lags


def figure(lags: pd.DataFrame) -> None:
    from mfe.plotting import INK2, SERIES, plt, save

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for col, lab, c in (("morning_wape", "Morning forecast, unchanged", SERIES[1]),
                        ("live_wape", "Live forecast, one hour ahead", SERIES[0])):
        ax.plot(lags.hours_since_onset, 100 * lags[col], "-o", ms=6, color=c, label=lab)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Hours since the shock began")
    ax.set_ylabel("Zone-level WAPE (%)")
    ax.set_title("Forecast error around demand shocks, scoring folds")
    ax.legend(loc="upper left")
    save(fig, "live_updates")


def main() -> None:
    p = tune(load_days(TUNE))
    test = load_days(TEST)
    res, lags = score(test, p)
    PARAM_FILE.write_text(json.dumps({"tuned_on": TUNE, "params": asdict(p)}, indent=2))
    out = {"tuned_on": TUNE, "scored_on": TEST, "origin": "06:00, targets 07:00-23:00",
           "shock_rule": f"borough off by >= {SHOCK_SIZE:.0%} for 2 consecutive hours, same sign, "
                         f">= {SHOCK_MIN_TRIPS} forecast trips/hour", "params": asdict(p), **res}
    (REPORTS / "live_updates.json").write_text(json.dumps(out, indent=2, default=float))
    lags.to_csv(REPORTS / "live_updates_by_lag.csv", index=False)
    if len(lags):
        figure(lags)
    print(json.dumps(out, indent=1, default=float))
    print(lags.round(4).to_string())


if __name__ == "__main__":
    main()
