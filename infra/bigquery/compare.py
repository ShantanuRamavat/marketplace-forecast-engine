"""Compare the dbt tables on BigQuery with the local DuckDB warehouse; write reports/bigquery.json.

Counts must be equal and money, miles and minutes must agree to 1 part in a million (float sums
depend on order). Medians are not compared: BigQuery's are approximate, DuckDB's are exact.

    python infra/bigquery/compare.py --project P --build dbt/target/run_results.json
    python infra/bigquery/compare.py --local-only      # print the local side, no cloud access
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUDGET_BYTES = 5 * 10**9
REL_TOL = 1e-6

# {d} is the dataset prefix. Each query returns one row and is valid on both engines.
CHECKS = {
    "dim_zones": "select count(*) as n_rows, count(distinct borough) as boroughs from {d}dim_zones",
    "fct_zone_hour_demand": """
        select count(*) as n_rows, sum(trips) as trips, sum(uber_trips) as uber_trips,
               sum(lyft_trips) as lyft_trips, sum(cbd_fee_trips) as cbd_fee_trips,
               sum(case when trips = 0 then 1 else 0 end) as zero_hours, max(trips) as max_trips,
               sum(trips * zone_id) as trips_by_zone, sum(trips * extract(hour from hour_ts)) as trips_by_hour,
               sum(driver_pay) as driver_pay, sum(trip_miles) as trip_miles, sum(trip_minutes) as trip_minutes
        from {d}fct_zone_hour_demand""",
    "fct_zone_15min_demand": """
        select count(*) as n_rows, sum(trips) as trips, sum(trips * zone_id) as trips_by_zone,
               sum(trips * extract(minute from slot_ts)) as trips_by_minute from {d}fct_zone_15min_demand""",
    "fct_zone_pair_travel": """
        select count(*) as n_rows, sum(n_trips) as trips, sum(mean_miles * n_trips) as trip_miles
        from {d}fct_zone_pair_travel""",
    "fct_driver_pay_rates": """
        select count(*) as n_rows, sum(n_trips) as trips, sum(driver_pay) as driver_pay
        from {d}fct_driver_pay_rates""",
    "qa_trip_quality": """
        select count(*) as n_rows, sum(n_rows) as trips, sum(n_bad_time) as bad_time,
               sum(n_missing_zone) as missing_zone, sum(n_out_of_month) as out_of_month,
               sum(n_duplicates) as duplicates from {d}qa_trip_quality""",
}


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=REL_TOL)
    return a == b


def plain(row: dict) -> dict:
    """Whole numbers as int, everything else as float (engines return Decimal, HUGEINT and so on)."""
    return {k: int(v) if v == int(v) and not isinstance(v, float) else float(v) for k, v in row.items()}


def local() -> dict:
    import duckdb
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    out = {}
    for name, sql in CHECKS.items():
        cur = con.execute(sql.format(d=""))
        out[name] = plain(dict(zip([c[0] for c in cur.description], cur.fetchone())))
    return out


def cloud(project: str, dataset: str) -> tuple[dict, int]:
    from google.cloud import bigquery
    bq = bigquery.Client(project=project, location="US")
    out, scanned = {}, 0
    for name, sql in CHECKS.items():
        job = bq.query(sql.format(d=f"`{project}`.{dataset}."),
                       job_config=bigquery.QueryJobConfig(maximum_bytes_billed=BUDGET_BYTES,
                                                           use_query_cache=False))
        out[name] = plain(dict(next(iter(job.result())).items()))
        scanned += job.total_bytes_processed or 0
    return out, scanned


def raw_table(project: str) -> dict:
    from google.cloud import bigquery
    t = bigquery.Client(project=project, location="US").get_table(f"{project}.raw.fhvhv_trips")
    return {"rows": t.num_rows, "gb": round(t.num_bytes / 1e9, 1)}


def build_summary(path: str) -> dict:
    """What the last full `dbt build --target bq` did, from dbt's own run_results.json."""
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    if r["metadata"].get("adapter_type", "bigquery") != "bigquery" or r["args"].get("target") != "bq":
        raise SystemExit(f"{path} is not from a BigQuery run")
    kinds = [(x["unique_id"].split(".")[0], x["status"]) for x in r["results"]]
    return {"finished": r["metadata"]["generated_at"], "seconds": round(r["elapsed_time"], 1),
            "models_built": kinds.count(("model", "success")), "tests_passed": kinds.count(("test", "pass")),
            "tests": sum(k == "test" for k, _ in kinds),
            "gb_scanned": round(sum(x["adapter_response"].get("bytes_processed") or 0 for x in r["results"]) / 1e9, 1)}


def compare(a: dict, b: dict) -> dict:
    return {t: {k: {"local": v, "bigquery": b[t][k], "equal": same(v, b[t][k])} for k, v in row.items()}
            for t, row in a.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project")
    ap.add_argument("--dataset", default="mfe")
    ap.add_argument("--build", help="run_results.json of the dbt build to record")
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()
    mine = local()
    if args.local_only:
        print(json.dumps(mine, indent=1))
        raise SystemExit
    if not (args.project and args.build):
        ap.error("--project and --build are required")
    build = build_summary(args.build)
    theirs, scanned = cloud(args.project, args.dataset)
    tables = compare(mine, theirs)
    checks = [c for t in tables.values() for c in t.values()]
    report = {"raw_table": raw_table(args.project), "build": build, "checks": len(checks), "equal": sum(c["equal"] for c in checks),
              "relative_tolerance_for_decimals": REL_TOL, "gb_scanned": round(scanned / 1e9, 2), "tables": tables}
    (ROOT / "reports" / "bigquery.json").write_text(json.dumps(report, indent=1))
    for t, row in tables.items():
        for k, c in row.items():
            if not c["equal"]:
                print(f"DIFFERENT {t}.{k}: local {c['local']}, BigQuery {c['bigquery']}")
    print(f"{report['equal']} of {report['checks']} checks equal")
    raise SystemExit(report["equal"] != report["checks"])
