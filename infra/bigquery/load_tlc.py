"""Load monthly TLC Parquet files into BigQuery. WRITTEN, NOT RUN: this project had no GCP account.

One partition per day of request_datetime, clustered by pickup and dropoff zone, so the dbt models
(target ``bq``) scan only the dates they need. Files go through a Cloud Storage bucket, are loaded
into a staging table (load jobs are free), and are then inserted with their ``source_file`` name.

Cost guards: every query carries maximum_bytes_billed, the table refuses queries without a
date filter, and --dry-run prints the bytes each insert would scan.

    pip install google-cloud-bigquery google-cloud-storage
    python infra/bigquery/load_tlc.py --project P --bucket B --months 2026-07 2026-08 --dry-run
"""
from __future__ import annotations

import argparse
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "fhvhv"
BUDGET_BYTES = 50 * 10**9          # per query

DDL = """
create table if not exists `{t}` (
  source_file string not null, hvfhs_license_num string, dispatching_base_num string,
  originating_base_num string, request_datetime timestamp, on_scene_datetime timestamp,
  pickup_datetime timestamp, dropoff_datetime timestamp, PULocationID int64, DOLocationID int64,
  trip_miles float64, trip_time int64, base_passenger_fare float64, tolls float64, bcf float64,
  sales_tax float64, congestion_surcharge float64, airport_fee float64, tips float64,
  driver_pay float64, shared_request_flag string, shared_match_flag string,
  access_a_ride_flag string, wav_request_flag string, wav_match_flag string,
  cbd_congestion_fee float64
)
partition by date(request_datetime)
cluster by PULocationID, DOLocationID
options (require_partition_filter = true)
"""


def load(project: str, dataset: str, bucket: str, months: list[str], dry_run: bool) -> None:
    from google.cloud import bigquery, storage

    bq = bigquery.Client(project=project)
    gcs = storage.Client(project=project).bucket(bucket)
    table, staging = f"{project}.{dataset}.fhvhv_trips", f"{project}.{dataset}.fhvhv_staging"
    bq.create_dataset(dataset, exists_ok=True)
    bq.query(DDL.format(t=table)).result()
    cap = bigquery.QueryJobConfig(maximum_bytes_billed=BUDGET_BYTES)
    for m in months:
        name = f"fhvhv_tripdata_{m}.parquet"
        blob = gcs.blob(f"tlc/{name}")
        if not blob.exists():
            blob.upload_from_filename(str(RAW / name), timeout=1800)
        bq.load_table_from_uri(
            f"gs://{bucket}/tlc/{name}", staging,
            job_config=bigquery.LoadJobConfig(source_format="PARQUET",
                                              write_disposition="WRITE_TRUNCATE")).result()
        cols = [f.name for f in bq.get_table(staging).schema]
        # Rerunning a month replaces its rows. Two days of slack cover rows filed in the wrong month.
        delete = (f"delete from `{table}` where source_file = '{name}' and date(request_datetime) "
                  f"between date_sub('{m}-01', interval 2 day) and date_add(last_day('{m}-01'), interval 2 day)")
        insert = (f"insert into `{table}` (source_file, {', '.join(cols)}) "
                  f"select '{name}', {', '.join(cols)} from `{staging}`")
        if dry_run:
            j = bq.query(insert, job_config=bigquery.QueryJobConfig(dry_run=True))
            print(f"{m}: would scan {j.total_bytes_processed / 1e9:.1f} GB")
            continue
        bq.query(delete, job_config=cap).result()
        job = bq.query(insert, job_config=cap)
        job.result()
        print(f"{m}: {job.num_dml_affected_rows:,} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="raw")
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--months", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    load(a.project, a.dataset, a.bucket, a.months, a.dry_run)
