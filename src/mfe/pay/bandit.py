"""Which pay offer to make: contextual Thompson sampling vs fixed offers. SIMULATED acceptance.

A job (miles, minutes and hour from real July 2026 trips up to 10 miles) is offered at
multiplier m of the standard pay formula. If a driver declines, the job is offered again after
a delay that costs $2. A policy that keeps offering m therefore expects to spend

    cost(m) = m * formula_pay + 2 * (1 - p) / p          p = P(accept | m, job)

per accepted job. That is the quantity to minimise; regret is the gap to the best m per job.

Policies
* formula        always m = 1.0
* fixed_rule     m = 1.2 in rush hour, 1.0 otherwise (a sensible manual rule)
* tuned_fixed    first 1,000 jobs try every m at random, then the m with the lowest estimated
                 cost is used for good; its exploration cost counts, as for the bandit
* thompson       Bayesian logistic regression on offer and context, one posterior draw per job
* best_fixed     best single m in hindsight, knowing the true acceptance model (not achievable)
* oracle         best m per job, knowing the true model (not achievable)

    python -m mfe.pay.bandit
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, REPORTS, SETTINGS
from mfe.optimize.orders import fit_pay_rates
from mfe.sim.acceptance import Acceptance

ARMS = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75])
DELAY_COST = 2.0
JOBS, SEEDS, BATCH, EXPLORE = 10_000, 100, 50, 1_000
MAX_MILES = 10.0


def features(mult, miles, hour) -> np.ndarray:
    """What the learner knows: offer level and simple context flags, all linear."""
    m, miles, hour = np.broadcast_arrays(np.asarray(mult, float), miles, hour)
    return np.stack([np.ones_like(m), (m - 1) * 5, np.isin(hour, (7, 8, 9, 16, 17, 18, 19)) * 1.0,
                     ((hour >= 23) | (hour <= 4)) * 1.0, (miles < 1.5) * 1.0, miles / 5 - 1], axis=-1)


class BayesLogit:
    """Logistic regression with a Gaussian posterior (Laplace), updated batch by batch."""

    def __init__(self, d: int, prior_sd: float = 2.0):
        self.mean, self.prec = np.zeros(d), np.eye(d) / prior_sd ** 2

    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        w = self.mean.copy()
        for _ in range(8):
            p = 1 / (1 + np.exp(-X @ w))
            H = self.prec + (X * (p * (1 - p))[:, None]).T @ X
            step = np.linalg.solve(H, self.prec @ (w - self.mean) - X.T @ (y - p))
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        p = 1 / (1 + np.exp(-X @ w))
        self.prec = self.prec + (X * (p * (1 - p))[:, None]).T @ X
        self.mean = w

    def sample(self, rng: np.random.Generator, k: int) -> np.ndarray:
        L = np.linalg.cholesky(self.prec)
        return self.mean + np.linalg.solve(L.T, rng.standard_normal((len(self.mean), k))).T


def expected_cost(pay, p, delay: float = DELAY_COST):
    return pay + delay * (1 - p) / np.maximum(p, 1e-6)


def simulate(seed: int, jobs: pd.DataFrame, env: Acceptance) -> dict[str, dict]:
    rng = np.random.default_rng([SETTINGS.seed, seed])
    j = jobs.sample(JOBS, random_state=int(rng.integers(2 ** 31)))
    miles, hour, ref = j.miles.values, j.hour.values, j.formula_pay.values
    P = env.prob(ARMS[None], miles[:, None], hour[:, None])          # true acceptance, job x arm
    C = expected_cost(ARMS[None] * ref[:, None], P)
    # Same tries for every policy: job i accepts on the first k with U[i, k] < p.
    U = rng.random((JOBS, 60))
    best = C.min(1)

    def outcome(arm: np.ndarray, lo: int = 0, hi: int = JOBS):
        ok = U[lo:hi] < P[np.arange(lo, hi), arm][:, None]
        tries = np.where(ok.any(1), ok.argmax(1) + 1, ok.shape[1])
        return ARMS[arm] * ref[lo:hi] + DELAY_COST * (tries - 1), tries

    arms = {"formula": np.full(JOBS, 2),
            "fixed_rule": np.where(np.isin(hour, (7, 8, 9, 16, 17, 18, 19)), 4, 2),
            "best_fixed": np.full(JOBS, C.mean(0).argmin()), "oracle": C.argmin(1)}

    # Tuned fixed offer: estimate each arm's acceptance from random exploration.
    a = rng.integers(len(ARMS), size=EXPLORE)
    _, tries = outcome(a, 0, EXPLORE)
    n_acc = np.bincount(a, minlength=len(ARMS))
    n_try = np.bincount(a, weights=tries, minlength=len(ARMS))
    est = expected_cost(ARMS * ref[:EXPLORE].mean(), (n_acc + 1) / (n_try + 2))
    arms["tuned_fixed"] = np.r_[a, np.full(JOBS - EXPLORE, est.argmin())]

    model, ts = BayesLogit(6), np.empty(JOBS, int)
    Xall = features(ARMS[None], miles[:, None], hour[:, None])
    for lo in range(0, JOBS, BATCH):
        hi = min(lo + BATCH, JOBS)
        w = model.sample(rng, hi - lo)
        p = 1 / (1 + np.exp(-np.einsum("iaf,if->ia", Xall[lo:hi], w)))
        ts[lo:hi] = expected_cost(ARMS[None] * ref[lo:hi, None], p).argmin(1)
        _, tries = outcome(ts[lo:hi], lo, hi)
        X = np.repeat(Xall[np.arange(lo, hi), ts[lo:hi]], tries, axis=0)   # every try is a data point
        y = np.zeros(len(X))
        y[np.cumsum(tries) - 1] = 1
        model.update(X, y)
    arms["thompson"] = ts

    out = {}
    for name, arm in arms.items():
        cost, tries = outcome(arm)
        regret = C[np.arange(JOBS), arm] - best
        out[name] = {"cost_per_accepted": cost.mean(), "accept_rate": JOBS / tries.sum(),
                     "mean_multiplier": ARMS[arm].mean(), "regret_total": regret.sum(),
                     "cost_last_half": cost[JOBS // 2:].mean(), "curve": np.cumsum(regret)[99::100]}
    return out


def _ci(x) -> dict:
    x = np.asarray(x, float)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": x.mean(), "lo": x.mean() - h, "hi": x.mean() + h}


def load_jobs() -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "pay_trips_2026-07.parquet", columns=["request_ts", "miles", "minutes"])
    d = d[(d.miles > 0.3) & (d.miles <= MAX_MILES) & (d.minutes <= 60)].sample(200_000, random_state=0)
    f = fit_pay_rates()
    return pd.DataFrame({"miles": d.miles.values, "hour": pd.to_datetime(d.request_ts).dt.hour.values,
                         "formula_pay": (f["base"] + f["per_mile"] * d.miles
                                         + f["per_minute"] * d.minutes).values})


def run(seeds: int = SEEDS) -> dict:
    jobs = load_jobs()
    scenarios = {"base": Acceptance(), "drivers_less_willing": Acceptance(intercept=-0.4),
                 "drivers_more_willing": Acceptance(intercept=1.6),
                 "no_context_effects": Acceptance(peak=0, night=0, short=0, long_curve=0)}
    out = {"label": "SIMULATED acceptance; jobs are real trip distances, times and hours",
           "jobs_per_run": JOBS, "arms": ARMS.tolist(), "delay_cost_per_decline": DELAY_COST,
           "pay_formula": fit_pay_rates(), "scenarios": {}}
    curves = None
    for sc, env in scenarios.items():
        n = seeds if sc == "base" else max(seeds // 4, 5)
        runs = [simulate(s, jobs, env) for s in range(n)]
        names = list(runs[0])
        res = {k: {m: _ci([r[k][m] for r in runs]) for m in runs[0][k] if m != "curve"} for k in names}
        change = {b: {m: _ci([100 * (r["thompson"][m] / r[b][m] - 1) for r in runs])
                      for m in ("cost_per_accepted", "cost_last_half")}
                  for b in ("formula", "fixed_rule", "tuned_fixed", "best_fixed")}
        out["scenarios"][sc] = {"seeds": n, "true_model": env.__dict__, "policies": res,
                                "thompson_change_pct_vs": change}
        if sc == "base":
            curves = {k: np.array([r[k]["curve"] for r in runs]) for k in names}
    (REPORTS / "bandit.json").write_text(json.dumps(out, indent=2, default=float))
    figure(curves)
    return out


def figure(curves: dict) -> None:
    from mfe.plotting import INK2, SERIES, plt, save

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(1, curves["thompson"].shape[1] + 1) * 100
    for c, (k, label) in zip(SERIES, (("thompson", "Thompson sampling"), ("formula", "Formula pay"),
                                      ("fixed_rule", "Rush-hour rule"), ("tuned_fixed", "Tuned fixed offer"))):
        m = curves[k].mean(0)
        lo, hi = np.quantile(curves[k], [0.05, 0.95], axis=0)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(x, m, color=c, label=label)
    ax.set_xlabel("Jobs offered")
    ax.set_ylabel("Cumulative regret ($)")
    ax.set_title("Regret against the best offer per job (simulated acceptance)")
    ax.annotate("Bands: 5th-95th percentile over seeds", (1, 0), xycoords="axes fraction",
                xytext=(0, 6), textcoords="offset points", ha="right", color=INK2, fontsize=8)
    ax.legend(loc="upper left")
    save(fig, "bandit_regret")


if __name__ == "__main__":
    r = run()
    for sc, v in r["scenarios"].items():
        print(sc, v["seeds"])
        for k, m in v["policies"].items():
            print(f"  {k:12s} cost {m['cost_per_accepted']['mean']:.3f}  accept {m['accept_rate']['mean']:.3f}  "
                  f"mult {m['mean_multiplier']['mean']:.3f}  regret {m['regret_total']['mean']:.0f}")
        print("  change %", {b: [round(c["cost_per_accepted"][q], 2) for q in ("mean", "lo", "hi")]
                             for b, c in v["thompson_change_pct_vs"].items()})
