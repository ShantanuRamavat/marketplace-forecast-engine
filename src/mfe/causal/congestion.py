"""Effect of NYC congestion pricing (from January 5, 2025) on FHV pickups.

Unit: taxi zone x week (weeks start on Sunday, as does the policy).
Outcome: log weekly completed pickups.
Treated: zones inside the congestion relief zone (CRZ).

Designs
* DiD on year-over-year change: each week minus the same week 52 weeks earlier.
  Midtown and the outer boroughs have different seasons, so a plain before/after
  comparison mixes season with policy. This is the main specification.
* Plain DiD on levels, with the longer pre-period, for comparison and pre-trends.
* Controls: all non-CRZ zones, or the closest matches on pre-period behaviour.
* Border zones dropped in one version, since trips may move across the line.
* Placebo start dates inside the pre-period.
* Synthetic control on the CRZ average, with placebo groups for inference.

Standard errors come from one long-difference per zone, which is the same as
clustering by zone. Zones near each other share shocks, so they are optimistic;
the synthetic-control placebo groups are the check on that.

    python -m mfe.causal.congestion
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from mfe.config import CONGESTION_START, PROCESSED, REPORTS, SETTINGS
from mfe.data.tables import load_zones

START = pd.Timestamp("2023-11-05")          # first Sunday in the data
POLICY = pd.Timestamp(CONGESTION_START)
END = POLICY + pd.Timedelta(weeks=52)       # one year after; well before the forecast holdout
MIN_WEEKLY = 200                            # drop zones too small for a stable log


def weekly_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (weekly trips: week x zone, zone table, pre-period hour-of-week profile)."""
    wide = pd.read_parquet(PROCESSED / "demand_hourly.parquet")
    wide.columns = wide.columns.astype(int)
    wide = wide[(wide.index >= START) & (wide.index < END)]
    week = START + pd.to_timedelta((wide.index - START).days // 7 * 7, unit="D")
    trips = wide.groupby(week).sum()
    pre = wide[wide.index < POLICY]
    profile = pre.groupby(pre.index.dayofweek * 24 + pre.index.hour).mean()
    z = load_zones().set_index("zone_id")
    keep = trips[trips.index < POLICY].mean() >= MIN_WEEKLY
    keep &= z.is_airport.reindex(keep.index) == 0
    zones = z.loc[keep[keep].index]
    return trips[zones.index], zones, profile[zones.index]


def match_controls(trips: pd.DataFrame, zones: pd.DataFrame, profile: pd.DataFrame,
                   k: int = 3) -> pd.Series:
    """Control weights from k-nearest matching (with replacement) on pre-period behaviour only."""
    pre = np.log(trips[trips.index < POLICY] + 1)
    share = profile / profile.sum()
    hour, dow = profile.index % 24, profile.index // 24
    X = pd.DataFrame({
        "level": pre.mean(),
        "trend": np.polyfit(np.arange(len(pre)), pre.values, 1)[0],
        "volatility": pre.diff().std(),
        "night": share[(hour >= 22) | (hour < 4)].sum(),
        "morning": share[(hour >= 7) & (hour < 10) & (dow < 5)].sum(),
        "weekend": share[dow >= 5].sum(),
        "commercial": zones.share_com,
        "subway": np.log1p(zones.subway_density),
    })
    X = (X - X.mean()) / X.std()
    treated, control = X[zones.in_crz == 1], X[zones.in_crz == 0]
    w = pd.Series(0.0, index=control.index)
    for _, row in treated.iterrows():
        w[((control - row) ** 2).sum(axis=1).nsmallest(k).index] += 1.0 / k
    return w[w > 0]


def _wls(delta: np.ndarray, treat: np.ndarray, w: np.ndarray) -> dict:
    """Weighted difference in means of zone-level changes with an HC2 standard error."""
    out, var = {}, 0.0
    for g in (1, 0):
        d, wi = delta[treat == g], w[treat == g]
        p = wi / wi.sum()
        m = (p * d).sum()
        var += (p ** 2 * (d - m) ** 2 / np.maximum(1 - p, 1e-9)).sum()
        out[g] = m
    est, se = out[1] - out[0], np.sqrt(var)
    n_eff = min(1 / ((w[treat == g] / w[treat == g].sum()) ** 2).sum() for g in (0, 1))
    c = stats.t.ppf(0.975, max(n_eff - 1, 2))
    lo, hi = est - c * se, est + c * se
    return {"log_effect": est, "se": se, "pct": 100 * np.expm1(est),
            "pct_lo": 100 * np.expm1(lo), "pct_hi": 100 * np.expm1(hi),
            "n_treated": int((treat == 1).sum()), "n_control": int((treat == 0).sum())}


def did(series: pd.DataFrame, zones: pd.DataFrame, start: pd.Timestamp,
        weights: pd.Series | None = None, drop: set[int] = frozenset(),
        by_volume: pd.Series | None = None) -> dict:
    """DiD from one long difference (post mean minus pre mean) per zone."""
    ids = [i for i in series.columns if i not in drop
           and (zones.in_crz[i] == 1 or weights is None or weights.get(i, 0) > 0)]
    treat = zones.in_crz[ids].values
    w = np.array([1.0 if zones.in_crz[i] == 1 or weights is None else weights[i] for i in ids])
    if by_volume is not None:
        w = w * by_volume[ids].values
    delta = series.loc[series.index >= start, ids].mean() - series.loc[series.index < start, ids].mean()
    return _wls(delta.values, treat, w)


def event_study(series: pd.DataFrame, zones: pd.DataFrame, weights: pd.Series | None,
                bin_weeks: int = 4) -> tuple[pd.DataFrame, dict]:
    """Treated-control gap per bin relative to the last pre-policy bin, and a joint pre-trend test."""
    rel = ((series.index - POLICY).days // 7) // bin_weeks
    binned = series.groupby(rel).mean()
    binned = binned[series.groupby(rel).size() == bin_weeks]
    ids = [i for i in series.columns
           if zones.in_crz[i] == 1 or weights is None or weights.get(i, 0) > 0]
    treat = zones.in_crz[ids].values
    w = np.array([1.0 if zones.in_crz[i] == 1 or weights is None else weights[i] for i in ids])
    d = (binned - binned.loc[-1])[ids]
    rows = [{"bin": int(b), "week": POLICY + pd.Timedelta(weeks=int(b) * bin_weeks),
             **_wls(d.loc[b].values, treat, w)} for b in d.index if b != -1]
    pre = d[d.index < -1].T.values                       # zones x pre bins
    k, test = pre.shape[1], {}
    if k:
        diff, V = 0.0, 0.0
        for g, sign in ((1, 1), (0, -1)):
            x, p = pre[treat == g], w[treat == g] / w[treat == g].sum()
            m = p @ x
            V = V + ((x - m) * (p ** 2 / np.maximum(1 - p, 1e-9))[:, None]).T @ (x - m)
            diff = diff + sign * m
        wald = float(diff @ np.linalg.pinv(V) @ diff)
        test = {"pre_bins": k, "wald": wald, "p_value": float(stats.chi2.sf(wald, k)),
                "max_abs_pre_gap_pct": float(100 * np.abs(np.expm1(diff)).max())}
    return pd.DataFrame(rows), test


def _project_simplex(U: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean projection onto the simplex over the allowed columns."""
    V = np.where(allowed, U, -np.inf)
    S = -np.sort(-V, axis=1)
    finite = np.isfinite(S)
    css = np.cumsum(np.where(finite, S, 0), axis=1) - 1
    k = np.arange(1, U.shape[1] + 1)
    ok = finite & (np.where(finite, S, 0) - css / k > 0)
    r = U.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
    theta = css[np.arange(len(U)), r] / (r + 1)
    return np.where(allowed, np.maximum(U - theta[:, None], 0), 0)


def _simplex_ls(Y: np.ndarray, X: np.ndarray, allowed: np.ndarray | None = None,
                iters: int = 1500) -> np.ndarray:
    """min ||y - Xw||^2 with w on the simplex, for each row y of Y at once.

    ``allowed`` (rows x donors) restricts the donors of each problem.
    Accelerated projected gradient; returns one weight row per problem.
    """
    Y = np.atleast_2d(Y)
    allowed = np.ones((len(Y), X.shape[1]), bool) if allowed is None else allowed
    G, C = X.T @ X, Y @ X
    step = 1 / np.linalg.eigvalsh(G)[-1]
    W = V = allowed / allowed.sum(1, keepdims=True)
    a = 1.0
    for _ in range(iters):
        new = _project_simplex(V - step * (V @ G - C), allowed)
        a2 = (1 + np.sqrt(1 + 4 * a * a)) / 2
        V = new + (a - 1) / a2 * (new - W)
        done = np.abs(new - W).max() < 1e-7
        W, a = new, a2
        if done:
            break
    return W


def synthetic_control(logy: pd.DataFrame, zones: pd.DataFrame, n_placebo: int = 200) -> dict:
    """CRZ average vs a weighted mix of non-border control zones (series centred on the pre-period).

    Inference: repeat with random groups of control zones treated as if they were the CRZ, and
    rank the real post/pre error ratio among them.
    """
    pre = (logy.index < POLICY)
    c = logy - logy[pre].mean()
    donors = zones.index[(zones.in_crz == 0) & (zones.crz_border == 0)]
    crz = zones.index[zones.in_crz == 1]

    # Problem 0 is the real CRZ; the rest are placebo groups, which may not use their own zones.
    rng = np.random.default_rng(SETTINGS.seed)
    X = c[donors].values
    allowed = np.ones((1 + n_placebo, len(donors)), bool)
    Y = [c[crz].mean(axis=1).values]
    for i in range(1, 1 + n_placebo):
        g = rng.choice(len(donors), size=len(crz), replace=False)
        allowed[i, g] = False
        Y.append(X[:, g].mean(axis=1))
    Y = np.array(Y)
    W = _simplex_ls(Y[:, pre], X[pre], allowed)
    gaps = Y - W @ X.T
    all_ratios = np.sqrt((gaps[:, ~pre] ** 2).mean(1) / (gaps[:, pre] ** 2).mean(1))
    w, gap, ratio, ratios = W[0], gaps[0], all_ratios[0], all_ratios[1:]
    effects = gaps[1:, ~pre].mean(1)
    # Season-aligned version: each post week's gap minus the gap 52 weeks earlier. It rules season
    # out as the reason for a gap; it does not remove a slow drift that began before the policy.
    post = np.flatnonzero(~pre)
    aligned = (gaps[:, post] - gaps[:, post - 52]).mean(1)
    a_band = np.quantile(aligned[1:], [0.025, 0.975])
    top = pd.Series(w, index=donors).nlargest(8)
    eff = gap[~pre].mean()
    band = np.quantile(effects, [0.025, 0.975])
    return {
        "log_effect": float(eff), "pct": float(100 * np.expm1(eff)),
        "pct_lo": float(100 * np.expm1(eff - band[1])), "pct_hi": float(100 * np.expm1(eff - band[0])),
        "pre_rmspe": float(np.sqrt((gap[pre] ** 2).mean())), "post_pre_ratio": float(ratio),
        "placebo_groups": n_placebo,
        "p_value": float((1 + np.sum(ratios >= ratio)) / (1 + n_placebo)),
        "season_aligned": {
            "pct": float(100 * np.expm1(aligned[0])),
            "pct_lo": float(100 * np.expm1(aligned[0] - a_band[1])),
            "pct_hi": float(100 * np.expm1(aligned[0] - a_band[0])),
            "p_value": float((1 + np.sum(np.abs(aligned[1:]) >= abs(aligned[0]))) / (1 + n_placebo))},
        "top_donors": {zones.zone_name[i]: round(float(v), 3) for i, v in top.items() if v > 0.001},
        "_series": pd.DataFrame({"crz": c[crz].mean(axis=1), "synthetic": c[crz].mean(axis=1) - gap}),
    }


def run() -> dict:
    trips, zones, profile = weekly_panel()
    logy = np.log(trips + 1)
    yoy = (logy - logy.shift(52)).iloc[52:]
    weights = match_controls(trips, zones, profile)
    border = set(zones.index[zones.crz_border == 1])
    volume = trips[trips.index < POLICY].mean()
    # Placebos see only data from before the real start.
    pre_level, pre_yoy = logy[logy.index < POLICY], yoy[yoy.index < POLICY]
    est = {
        "yoy_matched": did(yoy, zones, POLICY, weights),
        "yoy_matched_no_border": did(yoy, zones, POLICY, weights, drop=border),
        "yoy_all_controls": did(yoy, zones, POLICY),
        "yoy_all_controls_no_border": did(yoy, zones, POLICY, drop=border),
        "yoy_all_controls_volume_weighted": did(yoy, zones, POLICY, by_volume=volume),
        "levels_matched": did(logy, zones, POLICY, weights),
        "levels_all_controls": did(logy, zones, POLICY),
        "placebo_yoy_2024-12-01": did(pre_yoy, zones, pd.Timestamp("2024-12-01"), weights),
        "placebo_levels_2024-07-07": did(pre_level, zones, pd.Timestamp("2024-07-07"), weights),
    }
    es_yoy, pre_yoy_test = event_study(yoy, zones, weights)
    es_lvl, pre_lvl_test = event_study(logy, zones, weights)
    es_yoy.to_csv(REPORTS / "causal_event_study_yoy.csv", index=False)
    es_lvl.to_csv(REPORTS / "causal_event_study_levels.csv", index=False)
    sc = synthetic_control(logy, zones)
    series = sc.pop("_series")
    series.to_csv(REPORTS / "causal_synthetic_control.csv")
    out = {
        "policy_start": str(POLICY.date()), "window": [str(START.date()), str(END.date())],
        "outcome": "log weekly completed FHV pickups (served demand)",
        "zones": {"treated": int(zones.in_crz.sum()), "controls": int((zones.in_crz == 0).sum()),
                  "matched_controls": len(weights), "border": len(border)},
        "main_spec": "yoy_matched", "estimates": est,
        "pre_trends": {"yoy": pre_yoy_test, "levels": pre_lvl_test},
        "synthetic_control": sc,
    }
    (REPORTS / "causal.json").write_text(json.dumps(out, indent=2, default=float))
    figure(es_yoy, es_lvl, series)
    return out


def figure(es_yoy: pd.DataFrame, es_lvl: pd.DataFrame, series: pd.DataFrame) -> None:
    from mfe.plotting import INK2, SERIES, plt, save

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.5), sharex=True)
    for ax, es, title in ((axes[0], es_yoy, "Year-over-year gap, CRZ vs matched zones"),
                          (axes[1], es_lvl, "Gap in levels, CRZ vs matched zones (season not removed)")):
        x = es.week + pd.Timedelta(weeks=2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.vlines(x, es.pct_lo, es.pct_hi, color=SERIES[0], lw=2)
        ax.plot(x, es.pct, "o", color=SERIES[0], ms=6)
        ax.set_title(title)
        ax.set_ylabel("% vs last 4 weeks\nbefore start")
    ax = axes[2]
    ax.plot(series.index, 100 * np.expm1(series.crz), color=SERIES[0], label="CRZ average")
    ax.plot(series.index, 100 * np.expm1(series.synthetic), color=SERIES[1], label="Synthetic control")
    ax.set_title("Weekly pickups, CRZ vs synthetic control")
    ax.set_ylabel("% vs pre-period mean")
    ax.set_ylim(top=48)
    ax.legend(loc="upper left", ncols=2)
    for ax in axes:
        ax.axvline(POLICY, color=INK2, lw=1, ls="--")
    axes[0].annotate("Congestion pricing starts", (POLICY, 1), xycoords=("data", "axes fraction"),
                     xytext=(-6, -4), textcoords="offset points", ha="right", va="top", color=INK2)
    save(fig, "congestion_pricing")


if __name__ == "__main__":
    r = run()
    for k, v in r["estimates"].items():
        print(f"{k:36s} {v['pct']:+6.2f}%  [{v['pct_lo']:+.2f}, {v['pct_hi']:+.2f}]  "
              f"controls={v['n_control']}")
    print("pre-trends", json.dumps(r["pre_trends"]))
    print("synthetic", json.dumps(r["synthetic_control"], default=float))
