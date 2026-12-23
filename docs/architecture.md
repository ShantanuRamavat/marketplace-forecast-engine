# Architecture

The decision layer (pay offers and bundling) is the center. Everything upstream feeds it, and the
simulator measures whether a better forecast changes what it costs to deliver a package.

```mermaid
flowchart LR
  subgraph Data
    TLC[TLC trip files<br/>36 months] --> DBT[dbt models and tests<br/>DuckDB locally, BigQuery target]
    WX[Weather forecasts] --> FEAT
    EV[Holidays and events] --> FEAT
    GEO[Zones, H3, land use, subway] --> FEAT
  end
  DBT --> FEAT[Feature builder<br/>one definition for training and serving]
  subgraph Forecasts
    FEAT --> LGBM[LightGBM quantiles]
    FEAT --> DEEP[Spatiotemporal net]
    GEO --> COLD[Hierarchical Bayes<br/>for new zones]
    LGBM --> CONF[Conformal calibration]
  end
  KAFKA[Kafka trip replay] --> LIVE[Live correction]
  CONF --> LIVE
  subgraph Decisions
    PAY[Pay model and bandit] --> SIM
    OPT[Bundling and routing] --> SIM
    LIVE --> SIM[SimPy marketplace<br/>simulated orders]
  end
  CONF --> API[FastAPI service]
  LIVE --> API
  PAY --> API
  API --> MON[Prometheus and Grafana]
  REG[Registry, shadow mode,<br/>promotion gate] --> API
```

## Where each part lives

| Part | Code | Output |
|---|---|---|
| Download and zone geometry | `src/mfe/data/` | `data/` (not committed) |
| Warehouse models and tests | `dbt/` | `data/warehouse.duckdb` |
| Data quality summary | `src/mfe/warehouse/quality.py` | `reports/data_quality.json` |
| Features | `src/mfe/features/` | shared by training, backtests and serving |
| Hourly, 15-minute, deep and cold-start forecasts | `src/mfe/forecast/` | `reports/forecast_*`, `reports/coldstart*` |
| Live updates | `src/mfe/streaming/` | `reports/live_updates*`, `reports/kafka_replay.json` |
| Pay model and offers | `src/mfe/pay/` | `reports/pay_model.json`, `reports/bandit.json` |
| Bundling and routing | `src/mfe/optimize/` | `reports/bundling.json` |
| Marketplace simulator | `src/mfe/sim/` | `reports/simulation*` |
| Congestion pricing study | `src/mfe/causal/` | `reports/causal*` |
| API, registry, gate, drift | `src/mfe/serving/`, `src/mfe/mlops/` | `reports/latency*`, `reports/mlops*` |
| Coverage and expansion | `src/mfe/coverage/` | `reports/coverage*` |
| Ops agent | `src/mfe/agent/` | `reports/agent_eval.json` |

## Design choices

**One feature definition.** `features/spec.py` builds every feature from an origin, a zone and a
horizon. Training, backtests and serving call the same code. `tests/test_leakage.py` corrupts all
demand after the origin and checks that no feature moves.

**Normalised target.** Demand is divided by the zone's four-week mean, so one model covers zones with
one trip a day and zones with hundreds an hour.

**Calibration by group.** Conformal corrections are computed per zone size, horizon band and holiday
flag. A single global correction can hit 80% on average while failing small zones or holidays. Holidays
are rare in a four-week calibration window, so scores from earlier holidays are carried forward in time.

**Exact, then heuristic.** Up to 10 orders, the bundler enumerates every feasible route and picks the cheapest set
that covers each order once, which is provably optimal. The number of routes grows too fast beyond
that, so larger cases use OR-Tools routing, and the gap to the exact answer is measured where both run.

**Warehouse work in chunks.** Duplicate checks run one monthly file at a time and exact travel-time medians
run over eight groups of zones. In one pass, each spills tens of gigabytes to disk on a 16 GB laptop.
On BigQuery the same models are single queries.

**Retraining waits for data.** The weekly cycle trains only when a check fails and there are weeks production has
not seen. Repeating the same weeks would produce the same model.

## What is not run

The Vertex AI files are written but not run. The warehouse was built once on BigQuery and matched the local one
(`reports/bigquery.json`); everything else reads the local warehouse. The dashboard is public as a static page; the API is not deployed.
