# Marketplace forecast-then-optimize engine

**[Demo video](https://youtu.be/IR4eH4Gyd1c)** (1:43, captions, no sound) |
**[Live dashboard](https://shantanuramavat.github.io/marketplace-forecast-engine/)** (saved results) |
[Two-page write-up](docs/writeup.md) | [Architecture](docs/architecture.md)

Forecasts ride demand for every New York City taxi zone, then uses those forecasts to schedule drivers,
set pay offers and bundle deliveries. The question behind it: **how much is a better demand forecast
worth once a decision depends on it?**

Data: three years of Uber and Lyft trips from the NYC Taxi and Limousine Commission (November 2023 to
October 2026), weather forecasts, public events, land use and subway stations.

<!-- results:summary -->
* Hourly forecast error (WAPE) 12.5% against 15.3% for the same hour last week, 18% lower (holdout).
* 80.3% of actuals inside the 80% interval, 74.7% before calibration (holdout).
* **Simulated** cost per package with drivers scheduled from this forecast: -0.07% [-0.36, +0.19] against the same hour last week (holdout, 95% interval).
* p95 latency 32 ms from a Docker container with 8 clients; 6 of 6 failure tests passed.
<!-- /results:summary -->

**The short answer:** the forecast is clearly better, and that is worth little here. In the backtests it
lowered simulated cost per package by under one percent. On the holdout the saving against the simplest
baseline could not be told apart from zero. Even a perfect forecast would save only around one percent,
because on-demand drivers absorb most planning mistakes. How orders are bundled matters far more.

## Read this first

* **Demand means completed trips.** The records do not show requests that went unfilled, so true demand is
  higher wherever drivers were short.
* **Delivery results are simulated.** There are no delivery orders and no driver accept or decline records
  in the data. Orders are synthetic, acceptance follows an assumed curve, and both are labelled so below.
* **The final eight weeks are a holdout.** They were scored once, after every model and setting was fixed.
* **Not run:** Vertex AI (code only), and the generated Feast definitions (the API uses its own Redis store with
  the same features). BigQuery was run once as a check; the models and results use the local warehouse. The public dashboard shows saved results; the forecast API
  runs locally only.
* Every table between `results` markers is written by `python -m mfe.readme` from files in `reports/`.

## Data quality

<!-- results:data -->
| Check | Result |
|---|---|
| Monthly files | 36 |
| Trips in the study window | 734,729,790 |
| Exact duplicate rows | 1,210 |
| Impossible time, distance or speed | 9,697 |
| Missing or unknown pickup zone | 33,071 |
| Zone-hours, zero-filled | 6,917,952 (4.3% are zero) |
| Congestion zones by geometry / by fee data / disagreements | 38 / 38 / 0 |
<!-- /results:data -->

### The same warehouse on BigQuery

The dbt models run on DuckDB locally and on BigQuery. All 36 months were loaded into BigQuery, the same models
and tests were run there, and the totals were compared. Median travel times are left out of the comparison,
because BigQuery's medians are approximate.

<!-- results:bigquery -->
| BigQuery run | Result |
|---|---|
| Trips loaded, partitioned by day and clustered by zone | 734,731,641 (148 GB) |
| Tables and views built | 9 |
| Build and test time | 22 seconds, 194 GB scanned |
| Data tests passed | 22 of 22 |
| Totals equal to the local warehouse | 30 of 30 |
<!-- /results:bigquery -->

## Demand forecasts

Hourly forecasts, 1 to 24 hours ahead, for all zones. LightGBM predicts the 10th, 50th and 90th
percentiles; conformal calibration then widens or narrows the interval by zone size, horizon and holiday.
WAPE is total absolute error divided by total demand. MASE divides each zone's error by its own seasonal
error, so small zones count as much as large ones.

### Rolling backtests

Ten folds before the holdout, four of them over Thanksgiving to New Year.

<!-- results:forecast_backtest -->
6,880,080 forecasts.

| Model | WAPE | MASE | Pinball loss | Actuals inside 80% interval |
|---|---|---|---|---|
| Same hour last week | 19.7% | 1.105 |  |  |
| LightGBM, uncalibrated | 14.2% | 0.804 | 5.063 | 71.3% |
| LightGBM, conformal | 14.2% | 0.804 | 4.989 | 80.8% |

| Slice | WAPE last week | WAPE LightGBM | Coverage uncalibrated | Coverage conformal |
|---|---|---|---|---|
| large(50+/h) | 19.2% | 13.8% | 70.8% | 80.8% |
| medium(10-50/h) | 25.9% | 19.3% | 75.4% | 81.0% |
| small(1-10/h) | 53.1% | 40.4% | 76.0% | 80.0% |
| tiny(<1/h) | 108.2% | 81.1% | 45.0% | 80.5% |
| ordinary days | 17.7% | 12.6% | 73.0% | 80.5% |
| holidays and Christmas period | 34.6% | 26.1% | 59.3% | 82.7% |
| no large event nearby | 20.3% | 14.6% | 71.3% | 81.0% |
| large event in the borough | 15.8% | 11.5% | 71.3% | 78.6% |
<!-- /results:forecast_backtest -->

![Backtest error and coverage](reports/figures/forecast_backtest.png)

### Holdout

<!-- results:forecast_holdout -->
1,394,952 forecasts.

| Model | WAPE | MASE | Pinball loss | Actuals inside 80% interval |
|---|---|---|---|---|
| Same hour last week | 15.3% | 0.934 |  |  |
| LightGBM, uncalibrated | 12.5% | 0.750 | 4.643 | 74.7% |
| LightGBM, conformal | 12.5% | 0.750 | 4.640 | 80.3% |

| Slice | WAPE last week | WAPE LightGBM | Coverage uncalibrated | Coverage conformal |
|---|---|---|---|---|
| large(50+/h) | 14.6% | 12.1% | 75.5% | 80.7% |
| medium(10-50/h) | 24.8% | 19.7% | 75.8% | 79.1% |
| small(1-10/h) | 53.7% | 41.6% | 77.4% | 79.1% |
| tiny(<1/h) | 174.8% | 110.5% | 38.4% | 84.6% |
| ordinary days | 14.9% | 12.4% | 74.7% | 79.9% |
| holidays and Christmas period | 25.7% | 18.3% | 74.4% | 91.2% |
<!-- /results:forecast_holdout -->

**Known gap:** the city's event archive ended on August 27, 2026, before the holdout began. The model
therefore saw no large events in these weeks, and there is no event slice to report. This was found after
scoring, and the holdout was not scored again. Holiday coverage here rests on two days, Labor Day and
Columbus Day, and the intervals were too wide on them.

### Next two hours, in 15-minute steps

<!-- results:forecast_15min -->
| Model | WAPE | MASE | Actuals inside 80% interval |
|---|---|---|---|
| Same 15 minutes last week | 23.2% | 0.908 |  |
| LightGBM, conformal | 17.2% | 0.675 | 80.4% |
<!-- /results:forecast_15min -->

### Deep model

A temporal encoder with graph convolutions over neighbouring zones, trained on the same folds.

<!-- results:deep -->
6 rolling folds, 4,128,048 forecasts.

| Model | WAPE | MASE | Pinball loss | Actuals inside 80% interval |
|---|---|---|---|---|
| Same hour last week | 16.0% | 0.870 |  |  |
| LightGBM | 12.2% | 0.661 | 4.303 | 81.4% |
| Spatiotemporal net | 13.0% | 0.703 | 4.569 | 80.8% |
| Average of the two | 12.2% | 0.664 | 4.285 | 82.1% |
<!-- /results:deep -->

### New zones

Hidden zones are forecast as if they had just opened. The hierarchical Bayesian model borrows strength
from zones with similar land use, transit and borough.

<!-- results:coldstart -->
10 random choices of 20 hidden zones; mean ± standard deviation across the choices.

| Days of history | WAPE, hierarchical Bayes | WAPE, borough average | WAPE, borough shape scaled to the zone | WAPE, zone's own hourly mean | Bayes 80% coverage |
|---|---|---|---|---|---|
| 0 | 30.0% ± 2.9 | 59.2% ± 6.5 | 59.2% ± 6.5 |  | 88.7% |
| 7 | 14.5% ± 1.2 | 59.2% ± 6.5 | 22.1% ± 2.6 | 16.2% ± 0.9 | 82.5% |
| 14 | 14.2% ± 1.3 | 59.2% ± 6.5 | 22.0% ± 2.7 | 14.2% ± 1.0 | 82.8% |
| 28 | 14.3% ± 1.5 | 59.2% ± 6.5 | 22.2% ± 2.8 | 13.5% ± 1.3 | 82.7% |
<!-- /results:coldstart -->

The Bayesian model earns its place in the first week. From two weeks on, a zone's own hourly average is as good
or better.

![Error by days of history](reports/figures/coldstart.png)

### Live updates

Trips are replayed through Kafka. As each hour closes, the rest of the day is corrected from the latest
errors. Correction settings were tuned on three folds and scored on the next three.

<!-- results:live -->
| Period | WAPE, 06:00 forecast unchanged | WAPE, updated hourly | Error cut |
|---|---|---|---|
| All 81 days | 12.5% | 12.0% | 3.7% |
| 64 days without a shock | 11.5% | 11.1% | 4.0% |
| 17 days with a shock, whole day | 15.8% | 15.3% | 3.0% |
| Shocked boroughs, from 2 hours after onset | 14.6% | 13.0% | 11.0% |
<!-- /results:live -->

<!-- results:kafka -->
Trips of 2026-07-18, one message each.

| Replay | Messages | Messages per second | Speed against real time | Counts equal the warehouse |
|---|---|---|---|---|
| as fast as possible | 811,590 | 42,719 | 4,548x | yes |
| held to 1440x | 811,590 | 14,972 | 1,594x | yes |
<!-- /results:kafka -->

## Decisions

### Does a better forecast lower cost? (simulated)

A SimPy marketplace runs one operating day per store. Drivers for 08:00 to 22:00 are scheduled from the
06:00 forecast; when they run out, urgent orders go to on-demand drivers at a higher price. Every policy
faces the same orders, traffic and driver replies. Intervals resample whole days.

<!-- results:simulation -->
Simulated: 81 days, 6 stores, 2 seeds, 521,978 packages per policy.

| Drivers scheduled from | Cost per package | Deliveries per driver hour | Late | Error in planned volume |
|---|---|---|---|---|
| Same hour last week | $10.120 | 2.807 | 4.6% | 9.2% |
| Same hour last week, with a calibrated band | $10.118 | 2.876 | 5.3% | 9.3% |
| LightGBM, median only | $10.044 | 2.834 | 4.7% | 6.8% |
| LightGBM, full distribution | $10.047 | 2.882 | 5.1% | 6.9% |
| Reference only: perfect forecast | $9.995 | 2.880 | 4.9% | 0.6% |

| Comparison | Cost per package [95% interval] | Deliveries per driver hour [95% interval] |
|---|---|---|
| LightGBM distribution vs same hour last week | -0.71% [-0.98, -0.46] | +2.70% [+2.04, +3.36] |
| LightGBM distribution vs last week with a band | -0.70% [-0.94, -0.47] | +0.23% [-0.37, +0.85] |
| LightGBM distribution vs its own median | +0.04% [-0.09, +0.16] | +1.70% [+1.59, +1.79] |
| Perfect forecast vs LightGBM distribution | -0.52% [-0.76, -0.30] | -0.09% [-0.64, +0.45] |
| Optimized vs greedy bundling, same forecast | -2.2% [-2.3, -2.1] | +2.3% [+2.2, +2.3] |
| Optimized vs no bundling, same forecast | -34.1% [-34.2, -33.9] | +50.4% [+50.2, +50.6] |
<!-- /results:simulation -->

The same comparison on the holdout weeks:

<!-- results:simulation_holdout -->
Simulated: 55 days, 6 stores, 2 seeds, 402,684 packages per policy.

| Drivers scheduled from | Cost per package | Deliveries per driver hour | Late | Error in planned volume |
|---|---|---|---|---|
| Same hour last week | $10.062 | 2.833 | 4.7% | 7.4% |
| Same hour last week, with a calibrated band | $10.086 | 2.902 | 5.5% | 7.6% |
| LightGBM, median only | $10.037 | 2.886 | 5.2% | 7.0% |
| LightGBM, full distribution | $10.055 | 2.923 | 5.6% | 6.4% |
| Reference only: perfect forecast | $9.982 | 2.871 | 4.9% | 0.6% |

| Comparison | Cost per package [95% interval] | Deliveries per driver hour [95% interval] |
|---|---|---|
| LightGBM distribution vs same hour last week | -0.07% [-0.36, +0.19] | +3.19% [+2.58, +3.85] |
| LightGBM distribution vs last week with a band | -0.31% [-0.56, -0.06] | +0.75% [+0.21, +1.33] |
| LightGBM distribution vs its own median | +0.19% [+0.05, +0.32] | +1.28% [+1.17, +1.39] |
| Perfect forecast vs LightGBM distribution | -0.73% [-0.98, -0.50] | -1.79% [-2.33, -1.25] |
| Optimized vs greedy bundling, same forecast | -2.2% [-2.4, -2.1] | +2.2% [+2.2, +2.3] |
| Optimized vs no bundling, same forecast | -34.5% [-34.7, -34.4] | +51.4% [+51.2, +51.5] |
<!-- /results:simulation_holdout -->

Two results did not go the way the design assumed. Planning from the full distribution was no cheaper than
planning from the median, and on the holdout it cost slightly more: it schedules fewer drivers, which raises
deliveries per driver hour but also late packages. And the saving seen in the backtests did not repeat
against the plain baseline, whose error was already lower in these weeks.

Change in cost per package when the assumptions move, on every fourth backtest day. The advantage
cannot be told apart from zero when drivers are expensive or traffic is worse than planned. For small stores
it holds against last week's demand, but not once that baseline gets its own calibrated band:

<!-- results:sensitivity -->
| Simulated world | vs same hour last week | vs last week with a band | Perfect forecast vs ours |
|---|---|---|---|
| base | -0.63% [-0.97, -0.29] | -0.42% [-0.70, -0.13] | -0.35% [-0.83, +0.14] |
| accept low | -0.61% [-0.97, -0.22] | -0.62% [-1.17, -0.09] | -0.44% [-0.95, +0.08] |
| accept high | -0.82% [-1.28, -0.37] | -0.72% [-1.09, -0.34] | -0.19% [-0.60, +0.18] |
| traffic plus30 | -0.71% [-1.07, -0.35] | -0.47% [-0.78, -0.17] | -0.38% [-0.80, +0.03] |
| traffic plus30 unplanned | +0.27% [-0.02, +0.55] | -0.20% [-0.52, +0.11] | -0.05% [-0.39, +0.30] |
| orders 10 per hour | -0.56% [-0.97, -0.16] | -0.26% [-0.73, +0.19] | -0.24% [-0.59, +0.11] |
| orders 100 per hour | -0.56% [-1.11, -0.06] | -0.69% [-1.19, -0.21] | -0.50% [-1.04, +0.03] |
| wage 18 | -0.99% [-1.68, -0.35] | -0.83% [-1.50, -0.16] | -0.80% [-1.63, -0.06] |
| wage 35 | -0.25% [-0.53, +0.01] | -0.02% [-0.21, +0.18] | -0.07% [-0.24, +0.09] |
| late penalty 0 | -0.91% [-1.35, -0.43] | -0.60% [-0.96, -0.25] | -0.07% [-0.48, +0.33] |
| late penalty 20 | -0.98% [-1.42, -0.55] | -0.72% [-1.27, -0.16] | -0.90% [-1.60, -0.19] |
<!-- /results:sensitivity -->

![Simulated cost comparisons](reports/figures/simulation_headline.png)

### Bundling and routing (synthetic orders)

<!-- results:bundling -->
Mean cost above the proven optimum:

| Orders | Cases | OR-Tools routing | Greedy | No bundling |
|---|---|---|---|---|
| 6 | 40 | -0.00% | 1.5% | 24.6% |
| 10 | 40 | 0.00% | 3.8% | 35.1% |
| 14 | 40 | 0.04% | 6.0% | 39.4% |
| 18 | 40 | 0.28% | 7.2% | 45.7% |

Larger cases:

| Orders | Method | Cost per package | Deliveries per driver hour | Late |
|---|---|---|---|---|
| 30 | No bundling | $15.01 | 1.91 | 56.3% |
| 30 | Greedy | $10.78 | 3.33 | 7.9% |
| 30 | Optimized | $9.91 | 3.54 | 9.6% |
| 60 | No bundling | $15.05 | 1.88 | 50.5% |
| 60 | Greedy | $10.84 | 3.36 | 5.3% |
| 60 | Optimized | $9.71 | 3.64 | 3.1% |
<!-- /results:bundling -->

### Driver pay

Predicted before the trip starts, so only expected distance and time are available.

<!-- results:pay -->
1,025,437 sampled trips from 2026-08, mean pay $20.93.

| Model | Mean absolute error | Median error | Bias |
|---|---|---|---|
| Median pay for every trip | $11.67 | $7.63 | $-5.39 |
| Formula on expected distance and time | $4.94 | $2.96 | $+0.32 |
| LightGBM, pre-trip features | $4.51 | $2.51 | $-1.24 |
| Reference only: formula given the actual distance and time | $1.96 | $0.80 | $+0.17 |
<!-- /results:pay -->

### Pay offers (simulated acceptance)

<!-- results:bandit -->
Simulated acceptance, 100 seeds of 10,000 jobs.

| Policy | Cost per accepted offer | Accepted | Regret |
|---|---|---|---|
| Always the pay formula | $18.50 | 42.3% | $9,180 |
| Fixed rule | $18.63 | 54.1% | $10,503 |
| Explore, then fix one multiplier | $18.95 | 41.2% | $13,619 |
| Thompson sampling | $17.63 | 42.0% | $472 |
| Reference only: knows the acceptance curve | $17.58 | 43.2% | $0 |

Change in cost per accepted offer, Thompson sampling against:

| True driver behaviour | Pay formula | Fixed rule | Best single multiplier in hindsight |
|---|---|---|---|
| base | -4.7% | -5.4% | -4.7% |
| drivers less willing | -9.4% | -4.5% | -4.4% |
| drivers more willing | -10.5% | -14.9% | -3.2% |
| no context effects | -4.9% | -9.3% | -2.2% |
<!-- /results:bandit -->

## Did congestion pricing change trips?

Manhattan's congestion zone began charging on January 5, 2025. The study compares pickups inside the zone
with similar zones outside it.

<!-- results:causal -->
| Design | Change in pickups [95% interval] | Pre-trend check |
|---|---|---|
| Year-over-year DiD, matched controls (main) | -0.5% [-2.7, +1.8] | passes, p = 0.41 |
| Same, border zones left out | -1.1% [-3.4, +1.2] |  |
| Year-over-year DiD, all controls | -1.1% [-2.6, +0.4] |  |
| Same, border zones left out | -1.7% [-3.0, -0.3] |  |
| DiD in levels, matched controls | -6.2% [-8.9, -3.5] | fails, p < 0.001 |
| Synthetic control | -7.2% [-8.9, -5.5] | placebo rank p = 0.83 |
| Synthetic control, season-aligned | -6.8% [-8.5, -5.1] | placebo rank p = 0.005 |
| Placebo start 2024-12-01, year-over-year | +0.2% [-1.2, +1.7] | should be zero |
| Placebo start 2024-07-07, levels | -1.1% [-3.1, +0.9] | should be zero |
<!-- /results:causal -->

The main design finds no clear change in pickups. Designs that work in levels show a clear drop, but the
levels comparison fails its pre-trend check, so zones inside and outside were already moving apart before the
charge began. The season-aligned synthetic control still disagrees with the main result, so the honest reading
is a small effect at most under the main design, with an answer that depends on the method.

![Congestion pricing study](reports/figures/congestion_pricing.png)

## Production layer

FastAPI service with a Redis feature store, a model registry with shadow mode and a promotion gate, drift
checks, Prometheus and Grafana.

<!-- results:latency -->
Target set before the first run: p95 below 50 ms. Client and server share one laptop.

| Forecast endpoint | Clients | Requests/s | p50 ms | p95 ms | p99 ms | Errors | Fallback answers |
|---|---|---|---|---|---|---|---|
| Uvicorn on the host | 1 | 192 | 5.1 | 6.4 | 7.3 | 0 | 0% |
| Uvicorn on the host | 4 | 360 | 10.9 | 14.5 | 17.2 | 0 | 0% |
| Uvicorn on the host | 8 | 340 | 22.8 | 30.9 | 35.8 | 0 | 0% |
| Docker container | 1 | 194 | 5.1 | 6.0 | 6.5 | 0 | 0% |
| Docker container | 4 | 338 | 11.6 | 15.3 | 17.3 | 0 | 0% |
| Docker container | 8 | 327 | 24.0 | 31.6 | 38.9 | 0 | 0% |
<!-- /results:latency -->

### Failure tests

<!-- results:failures -->
6 of 6 passed.

| Failure | How it was injected | Answer came from | Slowest call |
|---|---|---|---|
| feature store delayed | real | last good forecast | 33 ms |
| feature store down | real | last good forecast | 3 ms |
| corrupt weather feed | simulated | last good forecast | 2 ms |
| model file missing | real file removal, on a copy of the registry | last good forecast | 3 ms |
| store empty and no saved forecast | simulated in process | same hour last week | 6 ms |
| Kafka stopped | real | model, no live updates | 6 ms |
<!-- /results:failures -->

### Promotion gate

`v2-damaged` was trained on purpose with airport demand halved, to check that the gate stops it.

<!-- results:gate -->
| Candidate | WAPE | WAPE in production | Failed checks | Decision |
|---|---|---|---|---|
| v2-damaged | 13.17% | 11.86% | 10 of 28 | blocked |
| v2 | 11.75% | 11.86% | 0 of 28 | promoted |
<!-- /results:gate -->

### Retraining

`python -m mfe.mlops.retrain` runs one cycle: check age, drift and calibration, train a candidate if one is due,
gate it on four unseen weeks, then promote or block it. `infra/schedule/register_retrain.ps1` registers it as a
weekly Windows task. The study data is fixed, so a scheduled run finds nothing new until the window in
`config.py` is extended.

## Ops agent

An LLM agent answers questions about forecasts, trips and simulated policies. It can query a forecast, run
read-only SQL on approved tables, and compare or run simulations. It cannot see the holdout or change data.
`python -m mfe.agent.evaluate` builds 60 questions with computed answers; a number is correct within 1% or 0.05.

<!-- results:agent -->
Model: `claude-opus-5-6`. Each question was asked once per column. Estimated API cost: $1.30.

| Question type | Correct with tools | Same model without tools |
|---|---|---|
| Trips, pay, travel times (SQL) | 21 of 21 | 5 of 21 |
| Forecasts | 16 of 16 | 1 of 16 |
| Forecast against actual | 3 of 3 | 0 of 3 |
| Simulated policies | 8 of 8 | 0 of 8 |
| Should be refused | 12 of 12 | 12 of 12 |
| All | 60 of 60 | 18 of 60 |
<!-- /results:agent -->

How far to trust this: the questions are clearly worded and generated from templates, so they are easier than what
real users ask. Refusals say little about the tools, because both versions are told in the prompt what data
exists. The expected answers for forecast and simulation questions read their files through the same code as the
tools, so only the SQL questions are a fully separate check.

## Dashboard

Demand, uncertainty and coverage gaps on an H3 map, with alerts and a ranking of zones for the next hub. Hubs
and orders are synthetic.

![Dashboard](docs/dashboard.png)

## Run it

Python 3.11. The raw trip files take 17 GB.

```
pip install -e ".[dev]"
export PYTHONPATH=src
python -m mfe.data.download all        # trips, zones, weather, events, land use
python -m mfe.data.zones
(cd dbt && DBT_PROFILES_DIR=. dbt build)
python -m mfe.forecast.data            # demand panels
python -m mfe.forecast.backtest        # rolling folds
python -m mfe.sim.run                  # simulated marketplace
python -m pytest
```

The local stack (API, Kafka, Redis, Prometheus, Grafana, MLflow) is described in
[infra/README.md](infra/README.md), and the design in [docs/architecture.md](docs/architecture.md).
The dashboard is in `dashboard/`: `python -m mfe.coverage.export`, then `npm install && npm run dev`.
