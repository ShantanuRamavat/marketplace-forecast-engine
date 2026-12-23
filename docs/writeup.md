# What is a better demand forecast worth?

A delivery or ride marketplace decides every morning how many drivers to schedule, what to pay them and which
orders to combine. All three depend on demand nobody knows yet. This project builds a forecast for New York
City, connects it to those decisions, and measures what the improvement is worth.

## The forecast

The data is 735 million Uber and Lyft trips over three years, counted by taxi zone and hour. A LightGBM model
predicts the next 24 hours for each of 263 zones, as a range rather than a single number.

On the final eight weeks, scored once after everything was fixed, its error was 12.5% of demand. Repeating the
same hour of last week gives 15.3%. The 80% range contained the true value 80.3% of the time. Without the
calibration step it was 74.7%.

A spatiotemporal neural network did worse than LightGBM in the backtests: 13.0% error against 12.2%. Averaging
the two gave no meaningful gain, so LightGBM is the model that is served.

## The decision

There are no delivery orders in the data, so this part is **simulated**. Synthetic orders follow real ride
demand around six stores. Drivers are scheduled at 06:00 from a forecast; when they run out, urgent orders go to
on-demand drivers at a higher price. Every policy faces the same orders, traffic and driver replies.

| Change | Simulated cost per package, holdout |
|---|---|
| Our forecast instead of last week's demand | -0.07% (95% interval -0.36 to +0.19) |
| A perfect forecast instead of ours | -0.73% |
| Optimized bundling instead of none | -34.5% |

In the backtests the better forecast saved 0.71%. On the holdout that saving vanished. Last week's demand was
an easier baseline to match in those weeks, and the marketplace forgives mistakes: when too few drivers are
scheduled, on-demand drivers fill the gap for a little more money. Even perfect foresight would save under one
percent more.

So the useful answer is about priorities. In a marketplace like this one, work on bundling first. Ten
changes to the assumptions (driver willingness, traffic, order volume, wages, late fees) never made the better
forecast worth more than about one percent.

## What else came out of it

* **New zones.** With no history at all, a hierarchical Bayesian model forecasts a hidden zone with 30% error,
  against 59% for the borough average. After two weeks the zone's own hourly average is just as good.
* **Pay offers (simulated).** Thompson sampling cut the cost per accepted offer by 4.7% against always
  offering the standard pay.
* **Congestion pricing.** The main comparison finds no clear change in trips inside the zone: -0.5%, with an
  interval from -2.7% to +1.8%. Methods that compare raw levels show a drop, but those zones were already on a
  different path before the charge began.

## What to be careful about

* The records hold completed trips. Requests that nobody served are missing, so demand is understated where
  drivers were short.
* The simulator's assumptions are mine: how often drivers accept, what lateness costs, how fast on-demand
  drivers arrive. The README shows how the result moves when they change.
* The city's event archive ended before the holdout began, so the model saw no large events in those weeks. I
  found this after scoring and did not score again.
* Vertex AI and Feast files are written but were never run. The warehouse was also built on BigQuery, where its
  totals matched the local one.

Full tables: [README](../README.md). Design: [architecture](architecture.md).
