"""Tools the ops agent can call: forecasts, read-only SQL, and simulated policies."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from mfe.agent import sql_guard
from mfe.config import PROCESSED, REPORTS
from mfe.data.tables import load_zones

FOLD = "roll6"
STATISTICS = ("hourly", "total", "peak")
BUNDLING = ("none", "greedy", "optimized")


class ToolError(ValueError):
    """An expected failure; the message goes back to the model."""


@lru_cache(maxsize=1)
def forecasts() -> pd.DataFrame:
    """Newest forecast for each zone and hour in the last fold before the holdout."""
    p = pd.read_parquet(PROCESSED / "predictions" / f"lgbm_{FOLD}.parquet",
                        columns=["target", "zone_id", "h", "q10", "q50", "q90"])
    p = p.sort_values("h").drop_duplicates(["zone_id", "target"])
    return p.set_index(["zone_id", "target"]).sort_index()


@lru_cache(maxsize=1)
def _names() -> dict[str, int]:
    z = load_zones()
    return {n.lower(): int(i) for n, i in zip(z.zone_name, z.zone_id)}


def find_zone(zone: str) -> int:
    s = str(zone).strip().lower()
    ids = set(_names().values())
    if s.isdigit() and int(s) in ids:
        return int(s)
    if s in _names():
        return _names()[s]
    near = [n for n in _names() if s and s in n]
    raise ToolError(f"unknown zone '{zone}'" + (f"; did you mean: {', '.join(near[:6])}" if near else ""))


def query_forecast(zone: str, start: str, end: str, statistic: str) -> dict:
    if statistic not in STATISTICS:
        raise ToolError(f"statistic must be one of {STATISTICS}")
    zid = find_zone(zone)
    try:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
    except ValueError:
        raise ToolError("start and end must look like 2026-08-20 17:00") from None
    f = forecasts()
    t = f.index.get_level_values("target")
    lo, hi = t.min(), t.max()
    if a < lo or b > hi or a > b:
        raise ToolError(f"forecasts exist from {lo} to {hi} (hour starts); asked for {a} to {b}")
    d = f.loc[zid].loc[a:b, ["q10", "q50", "q90"]]
    if statistic == "total":
        return {"zone_id": zid, "hours": len(d), "total_median_forecast": round(float(d.q50.sum()), 3),
                "note": "sum of hourly medians; interval bounds do not add up, so none is given"}
    if statistic == "peak":
        i = d.q50.idxmax()
        return {"zone_id": zid, "peak_hour": str(i), **d.loc[i].round(3).to_dict()}
    if len(d) > 72:
        raise ToolError("hourly output is limited to 72 hours; shorten the range or use total/peak")
    return {"zone_id": zid, "rows": [{"hour": str(i), **r.round(3).to_dict()} for i, r in d.iterrows()]}


# --- simulated policies ----------------------------------------------------------------------

def _value(v):
    """A metric is a number, or an object holding its mean (and maybe an interval)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict) and isinstance(v.get("mean"), (int, float)):
        return float(v["mean"])
    return None


def policy_tables() -> dict[str, dict[str, dict]]:
    """{report: {policy: {metric: value}}} for every ``policies`` object in reports/simulation*.json."""
    out = {}

    def walk(node, path):
        if not isinstance(node, dict):
            return
        pol = node.get("policies")
        if isinstance(pol, dict) and pol and all(isinstance(v, dict) for v in pol.values()):
            out["/".join(path)] = pol
        elif isinstance(pol, list) and pol and all(isinstance(v, dict) and "policy" in v for v in pol):
            out["/".join(path)] = {v["policy"]: v for v in pol}
        for k, v in node.items():
            if k != "policies":
                walk(v, path + [str(k)])

    for p in sorted(REPORTS.glob("simulation*.json")):
        if "holdout" in p.stem:         # the agent never sees holdout results
            continue
        walk(json.loads(p.read_text()), [p.stem])
    return out


def list_policies() -> dict:
    return {k: sorted(v) for k, v in policy_tables().items()}


def compare_policies(policy_a: str, policy_b: str) -> dict:
    tables = policy_tables()
    if not tables:
        raise ToolError("no simulation report is available")
    for name, pol in tables.items():
        if policy_a in pol and policy_b in pol:
            rows = {}
            for m in pol[policy_a]:
                a, b = _value(pol[policy_a][m]), _value(pol[policy_b].get(m))
                if a is not None and b is not None:
                    rows[m] = {"a": a, "b": b, "b_minus_a": b - a,
                               "pct_change": 100 * (b / a - 1) if a else None}
            return {"source": name, "simulated": True, "policy_a": policy_a, "policy_b": policy_b,
                    "metrics": rows}
    raise ToolError(f"unknown policy pair; available: {json.dumps(list_policies())}")


def run_simulation(policy: str, seeds: int) -> dict:
    """Fresh run of one ``forecast|bundling`` policy on two days of the last backtest fold."""
    try:
        from mfe.sim import run as sim
    except ImportError:
        raise ToolError("the simulator is not installed; compare_policies reads saved results") from None
    forecast, _, bundling = policy.partition("|")
    if forecast not in sim.FORECASTS or bundling not in BUNDLING:
        raise ToolError(f"policy must be <forecast>|<bundling> with forecast in {sim.FORECASTS} "
                        f"and bundling in {BUNDLING}")
    if not 1 <= int(seeds) <= 3:
        raise ToolError("seeds must be between 1 and 3")
    todo = sim.tasks((FOLD,), int(seeds), {"base": (sim.BASE, None)}, ((forecast, bundling),), day_step=14)
    df = pd.DataFrame([r for t in todo for r in sim.one_day(t)])
    return {"simulated": True, "policy": policy, "seeds": int(seeds), "store_days": len(df),
            "note": "small run; saved results from compare_policies cover many more days",
            "metrics": {k: round(float(v), 4) for k, v in sim._metrics(df).items()}}


def run_sql(query: str) -> dict:
    try:
        return sql_guard.run_query(query)
    except sql_guard.QueryRejected as e:
        raise ToolError(f"rejected: {e}") from None
    except Exception as e:              # DuckDB errors: let the model correct its query
        raise ToolError(f"query failed: {str(e).splitlines()[0]}") from None


def _schema(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_TABLE_DOC = "\n".join(f"- {t}({c})" for t, (c, _) in sql_guard.TABLES.items())
SPECS = [
    {"name": "query_forecast", "strict": True,
     "description": "Forecast ride pickups for one taxi zone between two hours (both included): 10th, "
                    "50th and 90th percentiles. Use it for any question about a forecast or prediction. "
                    "It does not return actual pickups.",
     "input_schema": _schema(
         zone={"type": "string", "description": "Zone id, or the exact zone name"},
         start={"type": "string", "description": "First hour, as YYYY-MM-DD HH:00"},
         end={"type": "string", "description": "Last hour, as YYYY-MM-DD HH:00"},
         statistic={"type": "string", "enum": list(STATISTICS),
                    "description": "hourly = one row per hour; total = sum of medians; peak = busiest hour"})},
    {"name": "run_sql", "strict": True,
     "description": "Run one read-only DuckDB SELECT on the approved tables. Use it for actual pickups, "
                    "driver pay, travel times, zones and data quality. Trips are completed Uber and Lyft "
                    f"trips from 2023-11-01; hour_ts is New York local time.\n{_TABLE_DOC}",
     "input_schema": _schema(query={"type": "string", "description": "A single SELECT statement"})},
    {"name": "compare_policies", "strict": True,
     "description": "Compare two marketplace policies on saved simulation results. All values are "
                    "simulated. Policies are named <forecast>|<bundling>, for example "
                    "lgbm_dist|optimized. A wrong name returns the list of policies.",
     "input_schema": _schema(policy_a={"type": "string"}, policy_b={"type": "string"})},
    {"name": "run_simulation", "strict": True,
     "description": "Run a fresh, short simulation of one policy. Use it only when asked for a new run; "
                    "saved results come from compare_policies.",
     "input_schema": _schema(policy={"type": "string"},
                             seeds={"type": "integer", "description": "Number of random seeds, 1 to 3"})},
]
HANDLERS = {"query_forecast": query_forecast, "run_sql": run_sql,
            "compare_policies": compare_policies, "run_simulation": run_simulation}


def call(name: str, args: dict) -> tuple[str, bool]:
    """Run a tool. Returns (JSON text, is_error)."""
    if name not in HANDLERS:
        return f"unknown tool {name}", True
    try:
        return json.dumps(HANDLERS[name](**args), default=str), False
    except (ToolError, TypeError) as e:
        return str(e), True
