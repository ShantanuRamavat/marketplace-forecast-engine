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

## Written, not run

There was no Google Cloud account for this project, so these have never been executed:

* `bigquery/load_tlc.py`: loads the monthly files, partitioned by request date and clustered by zone,
  with a limit on bytes billed per query. `--dry-run` sends nothing.
* `bigquery/compare.py`: compares the dbt tables on BigQuery with the local warehouse.
* `vertex/`: training image and custom job spec for the scheduled retrain.
