# Local stack

Run from the repo root. Host ports are offset so the stack can run beside other projects.

| Service | Host port | Purpose |
|---|---|---|
| kafka | 19092 | trip stream for live updates |
| redis | 16379 | online feature store |
| api | 18000 | forecasts and pay estimates (`/docs`, `/health`, `/metrics`) |
| prometheus | 19090 | metrics and alert rules (`prometheus/alerts.yml`) |
| grafana | 13000 | "MFE forecast service" dashboard, read-only without login |
| mlflow | 15000 | experiment tracking |

```
docker compose -f infra/docker-compose.yml up -d kafka redis
docker compose -f infra/docker-compose.yml up -d --build
docker compose -f infra/docker-compose.yml down
```

Replay a day of trips through Kafka:

```
export PYTHONPATH=src
python -m mfe.streaming.live                              # tune and score live updates
python -m mfe.streaming.replay --extract --day 2026-07-10
KAFKA_BOOTSTRAP=localhost:19092 python -m mfe.streaming.replay --day 2026-07-10 --speed 0 1440
```

## BigQuery

Needs a Google Cloud project with billing (the free trial is enough) and a login with
`gcloud auth application-default login`.

```
python infra/bigquery/load_tlc.py --project P --all --dry-run     # sends nothing
python infra/bigquery/load_tlc.py --project P --all               # resumes if interrupted
cd dbt && GCP_PROJECT=P DBT_PROFILES_DIR=. dbt build --target bq && cd ..
python infra/bigquery/compare.py --project P --build dbt/target/run_results.json
```

Every query has a limit on bytes billed. The last command writes `reports/bigquery.json`. Delete the project
afterwards to stop storage costs.

## Written, not run

* `vertex/`: training image and custom job spec for the scheduled retrain.
