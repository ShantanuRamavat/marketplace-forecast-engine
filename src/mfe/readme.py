"""Fill the results sections of README.md from the files in reports/.

Text between ``<!-- results:NAME -->`` and ``<!-- /results:NAME -->`` is replaced by the output of
``section_NAME``. No result in the README is typed by hand. A missing report prints "not run yet".

    python -m mfe.readme          # rewrite README.md
    python -m mfe.readme --check  # fail if README.md is out of date
"""
from __future__ import annotations

import json
import re
import sys

from mfe import PROJECT_ROOT
from mfe.config import REPORTS

README = PROJECT_ROOT / "README.md"


def load(name: str) -> dict:
    return json.loads((REPORTS / f"{name}.json").read_text())


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def section_data() -> str:
    q = load("data_quality")
    c = q["crz_check"]
    return table(["Check", "Result"], [
        ["Monthly files", q["files"]],
        ["Trips in the study window", f"{q['rows_in_window']:,}"],
        ["Exact duplicate rows", f"{q['duplicate_rows']:,}"],
        ["Impossible time, distance or speed", f"{q['bad_time_rows']:,}"],
        ["Missing or unknown pickup zone", f"{q['missing_zone_rows']:,}"],
        ["Zone-hours, zero-filled", f"{q['zone_hours']:,} ({pct(q['zero_zone_hour_share'])} are zero)"],
        ["Congestion zones by geometry / by fee data / disagreements",
         f"{c['zones_flagged_by_geometry']} / {c['zones_flagged_by_fee']} / {len(c['disagreements'])}"],
    ])


def _forecast(tag: str) -> str:
    f = load(f"forecast_{tag}")
    o, n = f["overall"], f["overall"]["seasonal_naive"]
    r, c = o["lgbm_uncalibrated"], o["lgbm_conformal"]
    rows = [["Same hour last week", pct(n["wape"]), f"{n['mase']:.3f}", "", ""],
            ["LightGBM, uncalibrated", pct(r["wape"]), f"{r['mase']:.3f}", f"{r['pinball']:.3f}", pct(r["coverage80"])],
            ["LightGBM, conformal", pct(c["wape"]), f"{c['mase']:.3f}", f"{c['pinball']:.3f}", pct(c["coverage80"])]]
    out = [table(["Model", "WAPE", "MASE", "Pinball loss", "Actuals inside 80% interval"], rows)]
    sl = [[x["size_bucket"], pct(x["naive_wape"]), pct(x["cal_wape"]), pct(x["raw_coverage80"]),
           pct(x["cal_coverage80"])] for x in f["by"]["size_bucket"]]
    for key, names in (("special", {0: "ordinary days", 1: "holidays and Christmas period"}),
                       ("event", {0: "no large event nearby", 1: "large event in the borough"})):
        if len(f["by"][key]) < 2:        # one-sided slice: nothing to compare, or the feed is missing
            continue
        sl += [[names[int(x[key])], pct(x["naive_wape"]), pct(x["cal_wape"]), pct(x["raw_coverage80"]),
                pct(x["cal_coverage80"])] for x in f["by"][key]]
    out.append(table(["Slice", "WAPE last week", "WAPE LightGBM", "Coverage uncalibrated",
                      "Coverage conformal"], sl))
    return f"{f['rows']:,} forecasts.\n\n" + "\n\n".join(out)


def section_forecast_backtest() -> str:
    return _forecast("backtest")


def section_forecast_holdout() -> str:
    return _forecast("holdout")


def section_forecast_15min() -> str:
    f = load("forecast_15min")
    a, b = f["lgbm_conformal"], f["same_slot_last_week"]
    return table(["Model", "WAPE", "MASE", "Actuals inside 80% interval"], [
        ["Same 15 minutes last week", pct(b["wape"]), f"{b['mase']:.3f}", ""],
        ["LightGBM, conformal", pct(a["wape"]), f"{a['mase']:.3f}", pct(a["coverage80"])]])


def section_pay() -> str:
    p = load("pay_model")
    names = {"constant_median": "Median pay for every trip",
             "formula_expected_distance_time": "Formula on expected distance and time",
             "lightgbm_pre_trip": "LightGBM, pre-trip features",
             "reference_formula_actual_distance_time":
                 "Reference only: formula given the actual distance and time"}
    rows = [[v, f"${p['results'][k]['mae']:.2f}", f"${p['results'][k]['median_ae']:.2f}",
             f"${p['results'][k]['bias']:+.2f}"] for k, v in names.items()]
    return (f"{p['test']['trips']:,} sampled trips from {p['test']['month']}, mean pay "
            f"${p['mean_pay']:.2f}.\n\n" + table(["Model", "Mean absolute error", "Median error", "Bias"], rows))


def section_causal() -> str:
    c = load("causal")
    e, s = c["estimates"], c["synthetic_control"]

    def ci(x):
        return f"{x['pct']:+.1f}% [{x['pct_lo']:+.1f}, {x['pct_hi']:+.1f}]"

    p = c["pre_trends"]
    return table(["Design", "Change in pickups [95% interval]", "Pre-trend check"], [
        ["Year-over-year DiD, matched controls (main)", ci(e["yoy_matched"]), f"passes, p = {p['yoy']['p_value']:.2f}"],
        ["Same, border zones left out", ci(e["yoy_matched_no_border"]), ""],
        ["Year-over-year DiD, all controls", ci(e["yoy_all_controls"]), ""],
        ["Same, border zones left out", ci(e["yoy_all_controls_no_border"]), ""],
        ["DiD in levels, matched controls", ci(e["levels_matched"]), "fails, p < 0.001"],
        ["Synthetic control", ci(s), f"placebo rank p = {s['p_value']:.2f}"],
        ["Synthetic control, season-aligned", ci(s["season_aligned"]),
         f"placebo rank p = {s['season_aligned']['p_value']:.3f}"],
        ["Placebo start 2024-12-01, year-over-year", ci(e["placebo_yoy_2024-12-01"]), "should be zero"],
        ["Placebo start 2024-07-07, levels", ci(e["placebo_levels_2024-07-07"]), "should be zero"]])


def _ci(x: dict, d: int = 1, unit: str = "%") -> str:
    return f"{x['pct']:+.{d}f}{unit} [{x['lo']:+.{d}f}, {x['hi']:+.{d}f}]"


def section_summary() -> str:
    """Headline numbers. Holdout results replace backtest results once they exist."""
    def first(*names):
        for n in names:
            if (REPORTS / f"{n}.json").exists():
                return n, load(n)
        raise FileNotFoundError(names[0])

    fn, f = first("forecast_holdout", "forecast_backtest")
    h = f["headline"]
    where = "holdout" if fn.endswith("holdout") else "rolling backtests"
    out = [f"* Hourly forecast error (WAPE) {pct(h['wape_lgbm'])} against {pct(h['wape_naive'])} for the same hour "
           f"last week, {h['wape_reduction_pct']:.0f}% lower ({where}).",
           f"* {pct(h['coverage80_conformal'])} of actuals inside the 80% interval, "
           f"{pct(h['coverage80_uncalibrated'])} before calibration ({where})."]
    if (REPORTS / "simulation.json").exists():
        sn, s = first("simulation_holdout", "simulation")
        c = s["headline"]
        out.append(f"* **Simulated** cost per package with drivers scheduled from this forecast: "
                   f"{_ci(c['lgbm_dist_vs_naive_point']['cost_per_package'], 2)} against the same hour last week "
                   f"({'holdout' if sn.endswith('holdout') else 'backtest folds'}, 95% interval).")
    lat = load("latency_docker_container")
    w = max(lat["forecast"], key=lambda r: r["p95_ms"])
    t = load("failure_tests")
    out.append(f"* p95 latency {w['p95_ms']:.0f} ms from a Docker container with {w['clients']} clients; "
               f"{t['passed']} of {t['planned']} failure tests passed.")
    return "\n".join(out)


def section_deep() -> str:
    f = load("deep")
    names = {"seasonal_naive": "Same hour last week", "lgbm": "LightGBM", "deep": "Spatiotemporal net",
             "average_of_both": "Average of the two"}
    o = f["overall"]
    return f"{len(f['folds'])} rolling folds, {f['rows']:,} forecasts.\n\n" + table(
        ["Model", "WAPE", "MASE", "Pinball loss", "Actuals inside 80% interval"],
        [[v, pct(o[k]["wape"]), f"{o[k]['mase']:.3f}",
          f"{o[k]['pinball']:.3f}" if "pinball" in o[k] else "",
          pct(o[k]["coverage80"]) if "coverage80" in o[k] else ""] for k, v in names.items()])


def section_coldstart() -> str:
    c = load("coldstart")

    def cell(r, k):
        v = r[f"{k}_mean"]
        return "" if v != v else f"{pct(v)} ± {100 * r[f'{k}_std']:.1f}"

    return (f"{c['repeated_splits']['n']} random choices of {c['hidden_zones']} hidden zones; mean ± standard "
            "deviation across the choices.\n\n" + table(
                ["Days of history", "WAPE, hierarchical Bayes", "WAPE, borough average",
                 "WAPE, borough shape scaled to the zone", "WAPE, zone's own hourly mean", "Bayes 80% coverage"],
                [[r["days"], cell(r, "bayes_wape"), cell(r, "borough_average_wape"),
                  cell(r, "borough_scaled_wape"), cell(r, "own_mean_wape"), pct(r["bayes_coverage80_mean"])]
                 for r in c["repeated_splits"]["by_days"]]))


def section_live() -> str:
    d = load("live_updates")
    names = {"all_days": f"All {d['all_days']['days']} days",
             "ordinary_days": f"{d['ordinary_days']['days']} days without a shock",
             "days_with_a_shock": f"{d['days_with_a_shock']['days']} days with a shock, whole day",
             "from_2h_after_onset": "Shocked boroughs, from 2 hours after onset"}
    return table(["Period", "WAPE, 06:00 forecast unchanged", "WAPE, updated hourly", "Error cut"],
                 [[v, pct(d[k]["morning_wape"]), pct(d[k]["live_wape"]), f"{d[k]['error_cut_pct']:.1f}%"]
                  for k, v in names.items()])


def section_kafka() -> str:
    k = load("kafka_replay")
    return f"Trips of {k['day']}, one message each.\n\n" + table(
        ["Replay", "Messages", "Messages per second", "Speed against real time", "Counts equal the warehouse"],
        [["as fast as possible" if r["target_speed"] == "unthrottled" else f"held to {r['target_speed']:.0f}x",
          f"{r['messages_counted']:,}", f"{r['messages_per_second']:,.0f}", f"{r['speed_up_vs_real_time']:,.0f}x",
          "yes" if r["counts_match_warehouse"] else "NO"] for r in k["runs"]])


def section_bandit() -> str:
    b = load("bandit")
    names = {"formula": "Always the pay formula", "fixed_rule": "Fixed rule",
             "tuned_fixed": "Explore, then fix one multiplier", "thompson": "Thompson sampling",
             "oracle": "Reference only: knows the acceptance curve"}
    s = b["scenarios"]["base"]
    rows = [[v, f"${s['policies'][k]['cost_per_accepted']['mean']:.2f}",
             pct(s["policies"][k]["accept_rate"]["mean"]), f"${s['policies'][k]['regret_total']['mean']:,.0f}"]
            for k, v in names.items()]
    sc = [[k.replace("_", " ")] + [f"{x['thompson_change_pct_vs'][o]['cost_per_accepted']['mean']:+.1f}%"
                                   for o in ("formula", "fixed_rule", "best_fixed")]
          for k, x in b["scenarios"].items()]
    return (f"Simulated acceptance, {s['seeds']} seeds of {b['jobs_per_run']:,} jobs.\n\n"
            + table(["Policy", "Cost per accepted offer", "Accepted", "Regret"], rows)
            + "\n\nChange in cost per accepted offer, Thompson sampling against:\n\n"
            + table(["True driver behaviour", "Pay formula", "Fixed rule", "Best single multiplier in hindsight"], sc))


def section_bundling() -> str:
    b = load("bundling")
    gap = [[n, x["proven_optimal"], f"{x['routing']['mean']:.2f}%", f"{x['greedy']['mean']:.1f}%",
            f"{x['none']['mean']:.1f}%"] for n, x in b["gap_from_exact_pct"].items()]
    big = [[n, {"none": "No bundling", "greedy": "Greedy", "optimized": "Optimized"}[k],
            f"${x[k]['cost_per_package']['mean']:.2f}", f"{x[k]['deliveries_per_hour']['mean']:.2f}",
            pct(x[k]["late_share"]["mean"])] for n, x in b["large"].items() for k in ("none", "greedy", "optimized")]
    return ("Mean cost above the proven optimum:\n\n"
            + table(["Orders", "Cases", "OR-Tools routing", "Greedy", "No bundling"], gap)
            + "\n\nLarger cases:\n\n"
            + table(["Orders", "Method", "Cost per package", "Deliveries per driver hour", "Late"], big))


POLICY_NAMES = {"naive_point": "Same hour last week", "naive_dist": "Same hour last week, with a calibrated band",
                "lgbm_median": "LightGBM, median only", "lgbm_dist": "LightGBM, full distribution",
                "oracle": "Reference only: perfect forecast"}


def _simulation(name: str) -> str:
    s = load(name)
    rows = [[v, f"${m['cost_per_package']:.3f}", f"{m['deliveries_per_hour']:.3f}", pct(m["late_share"]),
             pct(m["planned_volume_wape"])] for k, v in POLICY_NAMES.items()
            for m in (s["policies"][f"{k}|optimized"],)]
    pairs = {"lgbm_dist_vs_naive_point": "LightGBM distribution vs same hour last week",
             "lgbm_dist_vs_naive_dist": "LightGBM distribution vs last week with a band",
             "lgbm_dist_vs_lgbm_median": "LightGBM distribution vs its own median",
             "oracle_vs_lgbm_dist": "Perfect forecast vs LightGBM distribution"}
    change = [[v, _ci(h["cost_per_package"], 2), _ci(h["deliveries_per_hour"], 2)]
              for k, v in pairs.items() for h in (s["headline"][k],)]
    change += [[v, _ci(h["cost_per_package"], 1), _ci(h["deliveries_per_hour"], 1)]
               for k, v in (("optimized_vs_greedy", "Optimized vs greedy bundling, same forecast"),
                            ("optimized_vs_none", "Optimized vs no bundling, same forecast"))
               for h in (s["bundling"][k],)]
    return (f"Simulated: {s['days']} days, {len(s['stores'])} stores, {s['seeds']} seeds, "
            f"{s['packages_per_policy']:,} packages per policy.\n\n"
            + table(["Drivers scheduled from", "Cost per package", "Deliveries per driver hour", "Late",
                     "Error in planned volume"], rows)
            + "\n\n" + table(["Comparison", "Cost per package [95% interval]",
                              "Deliveries per driver hour [95% interval]"], change))


def section_simulation() -> str:
    return _simulation("simulation")


def section_simulation_holdout() -> str:
    return _simulation("simulation_holdout")


def section_sensitivity() -> str:
    s = load("simulation")["sensitivity"]
    return table(["Simulated world", "vs same hour last week", "vs last week with a band",
                  "Perfect forecast vs ours"],
                 [[k.replace("_", " "), _ci(x["lgbm_dist_vs_naive_point"]["cost_per_package"], 2),
                   _ci(x["lgbm_dist_vs_naive_dist"]["cost_per_package"], 2),
                   _ci(x["oracle_vs_lgbm_dist"]["cost_per_package"], 2)] for k, x in s.items()])


def section_latency() -> str:
    rows = []
    for name, label in (("latency_local_uvicorn", "Uvicorn on the host"), ("latency_docker_container", "Docker container")):
        d = load(name)
        rows += [[label, r["clients"], f"{r['rps']:.0f}", f"{r['p50_ms']:.1f}", f"{r['p95_ms']:.1f}",
                  f"{r['p99_ms']:.1f}", r["errors"], pct(r["fallback_share"], 0)] for r in d["forecast"]]
    slo = d["slo"]
    return (f"Target set before the first run: p95 below {slo['p95_ms']} ms. Client and server share one laptop.\n\n"
            + table(["Forecast endpoint", "Clients", "Requests/s", "p50 ms", "p95 ms", "p99 ms", "Errors",
                     "Fallback answers"], rows))


def section_failures() -> str:
    f = load("failure_tests")
    label = {"last_good": "last good forecast", "seasonal_naive": "same hour last week", "model": "model, no live updates"}
    return f"{f['passed']} of {f['planned']} passed.\n\n" + table(
        ["Failure", "How it was injected", "Answer came from", "Slowest call"],
        [[t["failure"], t["injection"].split(":")[0], ", ".join(label.get(s, s) for s in t["during"]["sources"]),
          f"{t['during']['slowest_call_ms']:.0f} ms"] for t in f["tests"]])


def section_gate() -> str:
    g = load("mlops")
    return table(["Candidate", "WAPE", "WAPE in production", "Failed checks", "Decision"],
                 [[k, pct(v["candidate"]["wape"], 2), pct(v["production"]["wape"], 2),
                   f"{len(v['failed_checks'])} of {len(v['checks'])}", "promoted" if v["passed"] else "blocked"]
                  for k, v in g["gate"].items()])


def section_bigquery() -> str:
    b = load("bigquery")
    r, d = b["raw_table"], b["build"]
    return table(["BigQuery run", "Result"], [
        ["Trips loaded, partitioned by day and clustered by zone", f"{r['rows']:,} ({r['gb']:.0f} GB)"],
        ["Tables and views built", d["models_built"]],
        ["Build and test time", f"{d['seconds']:.0f} seconds, {d['gb_scanned']:.0f} GB scanned"],
        ["Data tests passed", f"{d['tests_passed']} of {d['tests']}"],
        ["Totals equal to the local warehouse", f"{b['equal']} of {b['checks']}"],
    ])


def section_agent() -> str:
    a = load("agent_eval")
    if a["status"] != "scored":
        return "_Not run yet._"
    t, n = a["with_tools"], a["same_model_without_tools"]
    label = {"sql": "Trips, pay, travel times (SQL)", "forecast": "Forecasts", "both": "Forecast against actual",
             "simulation": "Simulated policies", "refusal": "Should be refused"}

    def right(r, kind=None):
        g = [x["correct"] for x in r["questions"] if kind in (None, x["kind"])]
        return f"{sum(g)} of {len(g)}"

    rows = [[v, right(t, k), right(n, k)] for k, v in label.items()] + [["All", right(t), right(n)]]
    return (f"Model: `{a['model']}`. Each question was asked once per column. Estimated API cost: "
            f"${t['cost_usd'] + n['cost_usd']:.2f}.\n\n"
            + table(["Question type", "Correct with tools", "Same model without tools"], rows))


def render(text: str) -> str:
    def sub(m: re.Match) -> str:
        name = m.group(1)
        try:
            body = globals()[f"section_{name}"]()
        except FileNotFoundError:
            body = "_Not run yet._"
        return f"<!-- results:{name} -->\n{body}\n<!-- /results:{name} -->"

    return re.sub(r"<!-- results:(\w+) -->.*?<!-- /results:\1 -->", sub, text, flags=re.S)


if __name__ == "__main__":
    old = README.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv:
        sys.exit("README.md is out of date: run python -m mfe.readme" if new != old else 0)
    README.write_text(new, encoding="utf-8", newline="\n")
    print("README.md updated")
