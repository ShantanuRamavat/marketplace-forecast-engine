"""New-market forecasts: 20 hidden zones, as if they had just opened.

Hierarchical Bayesian model. For zone z and hour of week w, hourly trips are

    y ~ NegBin(mean = exp(level_z + m_w + sum_k phi_kw * s_zk), dispersion r)

* m_w and the profile shapes phi_k come from the known zones.
* Every zone coefficient c_z in (level, s_1..s_K) has a hierarchical prior
      c_z ~ Normal(a + x_z'b + u_borough(z), sigma^2),  u ~ Normal(0, omega^2),  b ~ Normal(0, lambda^2)
  with x_z = land use, building density, transit access, location and the level of known
  neighbouring zones. Its posterior is sampled with Gibbs steps (all conditionals are conjugate).
* With 0 days of history, the forecast is that prior. With d days, the zone's own hourly counts
  update it (Laplace approximation of the posterior).

Every history length is scored on the same four weeks, which end where the holdout starts.
Hidden zones never enter the shapes, the priors, the neighbour covariate or the dispersion.

Baselines: borough average (mean hourly profile of the borough's known zones), the same profile
rescaled to the zone's own history, and the zone's own hour-of-week mean.

    python -m mfe.forecast.coldstart
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mfe.config import REPORTS, SETTINGS
from mfe.forecast.data import Panel, holdout_start, load_panel
from mfe.forecast.metrics import coverage, wape

W = 168
KNOWN_WEEKS, TEST_WEEKS, K = 8, 4, 6
MIN_HOURLY = 1.0          # below one trip an hour a zone is not a market worth opening
DAYS = SETTINGS.forecast.coldstart_days
COVARIATES = ["share_res", "share_com", "share_office", "share_retail", "log_density", "log_units",
              "log_subway", "km_to_subway", "km_to_midtown", "log_area", "in_crz", "nb_level"]


def pick_hidden(zones: pd.DataFrame, mean_hourly: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n zones spread over borough x size (below/above the borough median); airports excluded."""
    ok = (zones.is_airport.values == 0) & (mean_hourly >= MIN_HOURLY)
    z = pd.DataFrame({"i": np.arange(len(zones)), "b": zones.borough.values, "m": mean_hourly})[ok]
    z["big"] = z.m > z.groupby("b").m.transform("median")
    rng = np.random.default_rng(seed)
    z = z.iloc[rng.permutation(len(z))]
    # Proportional allocation: rank zones inside their stratum, take the lowest relative ranks.
    g = z.groupby(["b", "big"])
    z["rel"] = (g.cumcount() + rng.random(len(z))) / g.i.transform("size")
    return np.sort(z.nsmallest(n, "rel").i.values)


def gibbs(X: np.ndarray, borough: np.ndarray, y: np.ndarray, X_new: np.ndarray, b_new: np.ndarray,
          rng: np.random.Generator, draws: int = 1500, burn: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Posterior predictive mean and sd of the coefficient for new zones (hierarchical regression)."""
    nb = borough.max() + 1
    D = np.column_stack([np.ones(len(y)), X, np.eye(nb)[borough]])
    Dn = np.column_stack([np.ones(len(X_new)), X_new, np.eye(nb)[b_new]])
    m, s = y.mean(), y.std() + 1e-9
    t, p = (y - m) / s, X.shape[1]
    G, c = D.T @ D, D.T @ t
    sig2, om2, lam2 = 0.5, 0.2, 0.1
    keep = []
    for i in range(burn + draws):
        prec = np.concatenate([[1e-2], np.full(p, 1 / lam2), np.full(nb, 1 / om2)])
        L = np.linalg.cholesky(G / sig2 + np.diag(prec))
        mean = np.linalg.solve(L.T, np.linalg.solve(L, c / sig2))
        th = mean + np.linalg.solve(L.T, rng.normal(size=len(mean)))
        # Inverse-gamma(2, .) hyperpriors: weak, and proper for the six boroughs.
        sig2 = (0.5 + 0.5 * ((t - D @ th) ** 2).sum()) / rng.gamma(2 + len(t) / 2)
        lam2 = (0.1 + 0.5 * (th[1:p + 1] ** 2).sum()) / rng.gamma(2 + p / 2)
        om2 = (0.1 + 0.5 * (th[p + 1:] ** 2).sum()) / rng.gamma(2 + nb / 2)
        if i >= burn:
            keep.append(Dn @ th + np.sqrt(sig2) * rng.normal(size=len(Dn)))
    P = np.array(keep) * s + m
    return P.mean(0), P.std(0)


def laplace(y: np.ndarray, how: np.ndarray, base: np.ndarray, Phi: np.ndarray, mu0: np.ndarray,
            sd0: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mode and covariance of (level, shapes) given NegBin counts and a normal prior."""
    A = np.column_stack([np.ones(len(y)), Phi[how]])
    P0 = np.diag(1 / sd0 ** 2)

    def obj(c):
        eta = base[how] + A @ c
        return (y * eta - (y + r) * np.logaddexp(np.log(r), eta)).sum() - 0.5 * ((c - mu0) ** 2 / sd0 ** 2).sum()

    c, f = mu0.copy(), obj(mu0)
    for _ in range(100):
        mu = np.exp(np.clip(base[how] + A @ c, -20, 12))
        g = A.T @ ((y - mu) * r / (r + mu)) - P0 @ (c - mu0)
        Hs = (A * (mu * r / (r + mu))[:, None]).T @ A + P0       # expected information
        step, a = np.linalg.solve(Hs, g), 1.0
        while a > 1e-6 and obj(c + a * step) < f:
            a /= 2
        c = c + a * step
        new = obj(c)
        if abs(new - f) < 1e-8:
            break
        f = new
    return c, np.linalg.inv(Hs)


def covariates(p: Panel, level: np.ndarray, known: np.ndarray) -> np.ndarray:
    z = p.zones
    lat, lon = z.lat.values, z.lon.values
    dist = np.hypot((lat[:, None] - lat) * 111.2, (lon[:, None] - lon) * 84.2)
    np.fill_diagonal(dist, np.inf)
    dist[:, ~known] = np.inf                                     # only known zones inform neighbours
    dens = level - np.log(z.area_km2.values)
    nb = np.empty(len(z))
    for i in range(len(z)):
        adj = np.flatnonzero((p.adjacency[i] > 0) & known)
        j = adj if len(adj) else np.argsort(dist[i])[:3]
        nb[i] = dens[j].mean()
    X = pd.DataFrame({"share_res": z.share_res, "share_com": z.share_com, "share_office": z.share_office,
                      "share_retail": z.share_retail, "log_density": np.log1p(z.bldg_density),
                      "log_units": np.log1p(z.units_density), "log_subway": np.log1p(z.subway_density),
                      "km_to_subway": np.log1p(z.km_to_subway), "km_to_midtown": z.km_to_midtown,
                      "log_area": np.log(z.area_km2), "in_crz": z.in_crz, "nb_level": nb})[COVARIATES]
    X = X.values.astype(float)
    sd = X[known].std(0)
    return (X - X[known].mean(0)) / np.where(sd > 0, sd, 1)


def run_split(p: Panel, hidden: np.ndarray, seed: int, n_draws: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    T1 = p.idx(holdout_start()) if holdout_start() in p.slots else len(p.slots)
    T0 = T1 - TEST_WEEKS * W
    how = (p.slots.dayofweek * 24 + p.slots.hour).values
    known = np.ones(p.Y.shape[1], bool)
    known[hidden] = False
    Yk = p.Y[T0 - KNOWN_WEEKS * W:T0].astype(float).copy()
    Yk[:, hidden] = np.nan                                       # hidden history is off limits here
    hk = how[T0 - KNOWN_WEEKS * W:T0]
    prof = np.stack([Yk[hk == w].mean(0) for w in range(W)])     # 168 x zones
    mean = prof.mean(0)
    level = np.log(mean + 0.01)
    # City profile, then each zone's log shape, shrunk to the city's where counts are thin.
    good = known & (np.nan_to_num(mean) >= MIN_HOURLY)
    city = (prof[:, good] / mean[good]).mean(1)
    m_w = np.log(city)
    shape = np.log((prof * KNOWN_WEEKS + 2 * city[:, None] * mean) / (KNOWN_WEEKS + 2) / mean) - m_w[:, None]
    _, _, Vt = np.linalg.svd((shape[:, good] - shape[:, good].mean(0)).T, full_matrices=False)
    Phi = Vt[:K].T                                               # 168 x K, orthonormal
    coef = np.vstack([level, Phi.T @ shape])                     # (1 + K) x zones

    X = covariates(p, level, known)
    bor = pd.factorize(p.zones.borough)[0]
    mu0, sd0 = np.empty((1 + K, len(hidden))), np.empty((1 + K, len(hidden)))
    for k in range(1 + K):
        mu0[k], sd0[k] = gibbs(X[good], bor[good], coef[k, good], X[hidden], bor[hidden], rng)

    # Dispersion of hourly counts around the fitted profile, by size, from known zones.
    fit = np.exp(level + m_w[:, None] + Phi @ coef[1:])[hk]
    r = np.nansum(fit ** 2, 0) / np.maximum(np.nansum((Yk - fit) ** 2 - fit, 0), 1e-9)
    gi = np.flatnonzero(good)

    rows = []
    ht = how[T0:T1]
    for j, z in enumerate(hidden):
        peers = good & (bor == bor[z])
        base_b = prof[:, peers].mean(1)                          # borough average by hour of week
        y = p.Y[T0:T1, z].astype(float)
        for d in DAYS:
            hist = p.Y[T0 - 24 * d:T0, z].astype(float)
            hh = how[T0 - 24 * d:T0]
            c, V = mu0[:, j].copy(), np.diag(sd0[:, j] ** 2)
            rz = np.median(r[gi[np.argsort(np.abs(level[gi] - c[0]))[:25]]])
            if d:
                c, V = laplace(hist, hh, m_w, Phi, mu0[:, j], sd0[:, j], rz)
            rs = np.random.default_rng([seed, j, d])             # own stream per zone and history length
            dr = rs.multivariate_normal(c, V, n_draws)
            eta = dr[:, :1] + m_w + dr[:, 1:] @ Phi.T            # draws x 168
            mu = np.exp(np.minimum(eta, 12))
            sim = rs.poisson(rs.gamma(rz, mu / rz, (n_draws, W)))
            q10, q50, q90 = np.quantile(sim, [0.1, 0.5, 0.9], axis=0)
            scaled = base_b * (hist.sum() / base_b[hh].sum()) if d else base_b
            own = np.array([hist[hh == w].mean() for w in range(W)]) if d else np.full(W, np.nan)
            rows.append(pd.DataFrame({"zone_id": p.zone_ids[z], "borough": p.zones.borough[z], "days": d, "y": y,
                                      "bayes": np.median(mu, 0)[ht], "q10": q10[ht], "q90": q90[ht],
                                      "borough_average": base_b[ht], "borough_scaled": scaled[ht],
                                      "own_mean": own[ht]}))
    return pd.concat(rows, ignore_index=True)


MODELS = ["bayes", "borough_average", "borough_scaled", "own_mean"]


def score(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for d, g in df.groupby("days"):
        rec = {"days": d, "bayes_coverage80": coverage(g.y, g.q10, g.q90)}
        for m in MODELS:
            if g[m].notna().all():
                rec[f"{m}_wape"] = wape(g.y, g[m])
                rec[f"{m}_median_zone_wape"] = float(np.median([wape(x.y, x[m]) for _, x in g.groupby("zone_id")]))
        out.append(rec)
    return pd.DataFrame(out)


def run(n_splits: int = 10) -> dict:
    p = load_panel("hourly")
    T1 = p.idx(holdout_start())
    p = Panel(p.Y[:T1], p.slots[:T1], p.zones, p.adjacency, p.res)       # holdout never loaded
    ref = p.Y[-(KNOWN_WEEKS + TEST_WEEKS) * W:-TEST_WEEKS * W].mean(0)    # used only to choose zones
    n = SETTINGS.forecast.coldstart_zones
    frames, scores = [], []
    for s in range(n_splits):                                    # split 0 is the main result
        hidden = pick_hidden(p.zones, ref, n, SETTINGS.seed + s)
        df = run_split(p, hidden, SETTINGS.seed + s)
        frames.append(df)
        scores.append(score(df).assign(split=s))
    main, allsp = scores[0].drop(columns="split"), pd.concat(scores)
    main.to_csv(REPORTS / "coldstart_by_days.csv", index=False)
    per_zone = (frames[0].groupby(["zone_id", "borough", "days"])
                .apply(lambda g: pd.Series({"mean_hourly": g.y.mean(), **{f"{m}_wape": wape(g.y, g[m]) if g[m].notna().all()
                                                                          else np.nan for m in MODELS}}),
                       include_groups=False).reset_index())
    per_zone.to_csv(REPORTS / "coldstart_by_zone.csv", index=False)
    agg = allsp.groupby("days").agg(["mean", "std"]).drop(columns="split", level=0)
    agg.columns = ["_".join(c) for c in agg.columns]
    out = {"hidden_zones": n, "seed": SETTINGS.seed, "test_window": [str(p.slots[-TEST_WEEKS * W]), str(p.slots[-1])],
           "eligibility": f"non-airport zones with at least {MIN_HOURLY:g} trip per hour",
           "hidden_zone_names": p.zones.zone_name[p.zones.zone_id.isin(frames[0].zone_id)].tolist(),
           "main_split": main.to_dict("records"),
           "repeated_splits": {"n": n_splits, "by_days": agg.reset_index().to_dict("records")}}
    (REPORTS / "coldstart.json").write_text(json.dumps(out, indent=2, default=float))
    figure(agg.reset_index(), n_splits)
    return out


def figure(a: pd.DataFrame, n_splits: int) -> None:
    from mfe.plotting import SERIES, plt, save

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    names = {"bayes": "Hierarchical Bayes", "borough_average": "Borough average",
             "borough_scaled": "Borough average, rescaled to own history", "own_mean": "Own hour-of-week mean"}
    for (m, label), color in zip(names.items(), SERIES):
        d = a[a[f"{m}_wape_mean"].notna() & ((a.days > 0) | (m != "borough_scaled"))]
        y, e = 100 * d[f"{m}_wape_mean"], 100 * d[f"{m}_wape_std"]
        ax.errorbar(d.days, y, yerr=e, color=color, marker="o", ms=7, capsize=3, elinewidth=1, label=label)
    ax.set_xticks(DAYS)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Days of history in the new zone")
    ax.set_ylabel("WAPE, % of trips")
    ax.set_title(f"Forecast error in 20 unseen zones (mean and sd over {n_splits} random sets)")
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.6))
    save(fig, "coldstart")


if __name__ == "__main__":
    r = run()
    print(pd.DataFrame(r["main_split"]).round(3).T.to_string())
    print(pd.DataFrame(r["repeated_splits"]["by_days"]).round(3).T.to_string())
