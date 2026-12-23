"""Load monthly TLC Parquet files into BigQuery.

One partition per day of request_datetime, clustered by pickup and dropoff zone, so the dbt models
(target ``bq``) scan only the dates they need. Each file is uploaded into a staging table (load jobs
are free), then inserted with its ``source_file`` name. No storage bucket is needed.

Cost guards: every query carries maximum_bytes_billed and the table refuses queries without a date
filter. --dry-run uploads and changes nothing: it prints what would be sent and scanned.
A month whose row count already matches its file is skipped, so an interrupted load can be rerun.

    pip install google-cloud-bigquery
    python infra/bigquery/load_tlc.py --project P --months 2026-07 2026-08 --dry-run
    python infra/bigquery/load_tlc.py --project P --all
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "fhvhv"
LOCATION = "US"                    # must match the bq target in dbt/profiles.yml
BUDGET_BYTES = 50 * 10**9          # per query

COLUMNS = {
    "hvfhs_license_num": "string", "dispatching_base_num": "string", "originating_base_num": "string",
    "request_datetime": "timestamp", "on_scene_datetime": "timestamp", "pickup_datetime": "timestamp",
    "dropoff_datetime": "timestamp", "PULocationID": "int64", "DOLocationID": "int64",
    "trip_miles": "float64", "trip_time": "int64", "base_passenger_fare": "float64", "tolls": "float64",
    "bcf": "float64", "sales_tax": "float64", "congestion_surcharge": "float64", "airport_fee": "float64",
    "tips": "float64", "driver_pay": "float64", "shared_request_flag": "string",
    "shared_match_flag": "string", "access_a_ride_flag": "string", "wav_request_flag": "string",
    "wav_match_flag": "string",
    "cbd_congestion_fee": "float64",   # only in files from 2025-01 on
}


def ddl(table: str) -> str:
    cols = ",\n  ".join(f"{c} {t}" for c, t in COLUMNS.items())
    return (f"create table if not exists `{table}` (\n  source_file string not null,\n  {cols}\n)\n"
            "partition by date(request_datetime)\ncluster by PULocationID, DOLocationID\n"
            "options (require_partition_filter = true)")


def month_filter(month: str) -> str:
    """Partition filter for one file. Two days of slack cover rows filed in the wrong month."""
    return (f"date(request_datetime) between date_sub(date '{month}-01', interval 2 day) "
            f"and date_add(last_day(date '{month}-01'), interval 2 day)")


def insert_sql(table: str, staging: str, name: str, present: list[str]) -> str:
    """Insert one staged file. Types are cast, because Parquet times without a zone load as DATETIME."""
    unknown = set(present) - set(COLUMNS)
    if unknown:
        raise ValueError(f"{name} has columns the table does not: {sorted(unknown)}")
    cols = [c for c in COLUMNS if c in present]
    picks = ", ".join(f"cast({c} as {COLUMNS[c]})" for c in cols)
    return (f"insert into `{table}` (source_file, {', '.join(cols)})\n"
            f"select '{name}', {picks} from `{staging}`")


def load(project: str, dataset: str, months: list[str], dry_run: bool) -> None:
    files = {m: RAW / f"fhvhv_tripdata_{m}.parquet" for m in months}
    missing = [m for m, f in files.items() if not f.exists()]
    if missing:
        raise SystemExit(f"no local file for: {', '.join(missing)}")
    if dry_run:
        for m, f in files.items():
            meta = pq.ParquetFile(f)
            insert_sql("t", "s", f.name, meta.schema_arrow.names)      # fails on an unknown column
            print(f"{m}: would upload {f.stat().st_size / 1e9:.2f} GB, {meta.metadata.num_rows:,} rows")
        print(f"total {sum(f.stat().st_size for f in files.values()) / 1e9:.1f} GB. Nothing was sent.")
        return

    from google.cloud import bigquery

    bq = bigquery.Client(project=project, location=LOCATION)
    table, staging = f"{project}.{dataset}.fhvhv_trips", f"{project}.{dataset}.fhvhv_staging"
    bq.create_dataset(dataset, exists_ok=True)
    bq.query(ddl(table)).result()

    def run(sql: str):
        job = bq.query(sql, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=BUDGET_BYTES))
        return job, job.result()

    def loaded(month: str, name: str) -> int:
        _, rows = run(f"select count(*) from `{table}` where source_file = '{name}' and {month_filter(month)}")
        return next(iter(rows))[0]

    for m, f in files.items():
        start, meta = time.time(), pq.ParquetFile(f)
        expected = meta.metadata.num_rows
        have = loaded(m, f.name)
        if have == expected:
            print(f"{m}: already loaded, {have:,} rows", flush=True)
            continue
        with f.open("rb") as fh:
            bq.load_table_from_file(
                fh, staging, size=f.stat().st_size, timeout=600,
                job_config=bigquery.LoadJobConfig(source_format="PARQUET",
                                                  write_disposition="WRITE_TRUNCATE")).result()
        if have:                                                       # a partial or outdated month
            run(f"delete from `{table}` where source_file = '{f.name}' and {month_filter(m)}")
        job, _ = run(insert_sql(table, staging, f.name, meta.schema_arrow.names))
        if job.num_dml_affected_rows != expected:
            raise SystemExit(f"{m}: inserted {job.num_dml_affected_rows:,} rows, file has {expected:,}")
        print(f"{m}: {expected:,} rows in {time.time() - start:.0f}s", flush=True)
    bq.delete_table(staging, not_found_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="raw")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--months", nargs="+", metavar="YYYY-MM")
    which.add_argument("--all", action="store_true", help="every monthly file on disk")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    picked = a.months or sorted(re.search(r"\d{4}-\d{2}", f.name)[0] for f in RAW.glob("fhvhv_tripdata_*.parquet"))
    load(a.project, a.dataset, picked, a.dry_run)
