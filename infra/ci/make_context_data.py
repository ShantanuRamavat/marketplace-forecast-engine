"""Create synthetic weather and event files so feature tests can run in CI, where no data exists.

Values are random; only the file names, columns and time range match the real downloads.
Refuses to overwrite existing files, so it is safe to run on a machine with real data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

raw = Path(__file__).resolve().parents[2] / "data" / "raw"
weather, events = raw / "weather" / "weather_forecast.parquet", raw / "events" / "large_events.parquet"
if weather.exists() or events.exists():
    sys.exit("data already present; nothing written")
rng = np.random.default_rng(0)
t = pd.date_range("2023-11-01", "2026-11-01", freq="h", inclusive="left")
weather.parent.mkdir(parents=True, exist_ok=True)
events.parent.mkdir(parents=True, exist_ok=True)
rain = rng.exponential(0.1, len(t)) * (rng.random(len(t)) < 0.1)
pd.DataFrame({"time": t, "temperature_2m": 12 + 12 * np.sin(2 * np.pi * (t.dayofyear - 110) / 365),
              "precipitation": rain, "rain": rain, "snowfall": 0.0,
              "wind_speed_10m": rng.gamma(4, 3, len(t))}).to_parquet(weather, index=False)
start = pd.Series(t[rng.integers(0, len(t), 500)])
pd.DataFrame({"start_date_time": start.astype(str),
              "end_date_time": (start + pd.Timedelta(hours=5)).astype(str),
              "event_borough": rng.choice(["Manhattan", "Brooklyn", "Queens"], 500)}).to_parquet(events, index=False)
print("synthetic weather and events written")
