"""Read-only SQL for the ops agent, limited to approved tables.

Three independent layers:
1. the query must parse as one SELECT, and may name only approved tables;
2. it runs in an in-memory DuckDB where those tables are views over the warehouse, which is
   attached READ_ONLY. The views stop at the start of the holdout;
3. that connection has file and network access switched off and its settings locked.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp

from mfe.config import WAREHOUSE_DB
from mfe.forecast.data import holdout_start

MAX_ROWS = 200
# table -> (columns shown to the agent, filter that keeps the holdout out)
_H = holdout_start()
TABLES = {
    "dim_zones": ("zone_id, borough, zone_name, service_zone", None),
    "fct_zone_hour_demand": (
        "zone_id, hour_ts, trips, uber_trips, lyft_trips, driver_pay, passenger_fare, trip_miles, "
        "trip_minutes, cbd_fee_trips", f"hour_ts < timestamp '{_H}'"),
    "fct_driver_pay_rates": (
        "zone_id, month, hour_of_day, n_trips, driver_pay, trip_miles, trip_minutes, pay_per_mile, "
        "pay_per_minute, pay_share_of_fare", f"month < timestamp '{_H:%Y-%m}-01'"),
    "fct_zone_pair_travel": (
        "pu_zone, do_zone, hour_of_day, n_trips, median_miles, median_minutes, mean_miles, "
        "mean_minutes", None),      # built from trips before July 2026
    "qa_trip_quality": (
        "source_file, n_rows, n_bad_time, n_missing_zone, min_request, max_request, "
        "n_out_of_month, n_duplicates", f"source_file < 'fhvhv_tripdata_{_H:%Y-%m}'"),
}


class QueryRejected(ValueError):
    """The query is not a read-only SELECT over approved tables."""


def check(sql: str) -> str:
    """Return the query in canonical form, or raise QueryRejected."""
    try:
        stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.SqlglotError as e:
        raise QueryRejected(f"could not parse the query: {str(e).splitlines()[0]}") from None
    if len(stmts) != 1:
        raise QueryRejected("send exactly one statement")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise QueryRejected("only SELECT queries are allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise QueryRejected("table functions and file reads are not allowed")
        name = t.name.lower()
        if t.db or t.catalog or (name not in TABLES and name not in ctes):
            raise QueryRejected(f"table '{t.sql()}' is not approved; use one of {', '.join(TABLES)}")
    if tree.find(exp.Into, exp.Command, exp.DML, exp.DDL) is not None and not isinstance(
            tree, (exp.Select, exp.SetOperation)):
        raise QueryRejected("only SELECT queries are allowed")
    if tree.args.get("into") is not None:
        raise QueryRejected("SELECT INTO is not allowed")
    return tree.sql(dialect="duckdb")


def connect(db=WAREHOUSE_DB):
    """In-memory connection that exposes only the approved views."""
    import duckdb

    con = duckdb.connect(config={"threads": 2, "memory_limit": "1GB"})
    con.execute(f"attach '{str(db).replace(chr(92), '/')}' as wh (read_only)")
    for name, (cols, where) in TABLES.items():
        con.execute(f"create view {name} as select {cols} from wh.main.{name}"
                    + (f" where {where}" if where else ""))
    con.execute("set enable_external_access = false")
    con.execute("set lock_configuration = true")
    return con


def run_query(sql: str, con=None) -> dict:
    """Validate and run a query. At most MAX_ROWS rows come back."""
    clean = check(sql)
    own = con is None
    con = connect() if own else con
    try:
        cur = con.execute(clean)
        rows = cur.fetchmany(MAX_ROWS + 1)
        return {"columns": [d[0] for d in cur.description], "rows": [list(r) for r in rows[:MAX_ROWS]],
                "truncated": len(rows) > MAX_ROWS}
    finally:
        if own:
            con.close()
