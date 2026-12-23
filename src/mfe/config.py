"""Central configuration. Every path lives under the project root."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from mfe import PROJECT_ROOT

DATA = PROJECT_ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = PROJECT_ROOT / "models"
WAREHOUSE_DB = DATA / "warehouse.duckdb"

for _p in (RAW, INTERIM, PROCESSED, REPORTS, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

TLC_BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
EVENTS_URL = "https://data.cityofnewyork.us/resource/tvpp-9vvx.json"

# Central Park; Open-Meteo snaps to the nearest grid cell.
NYC_LAT, NYC_LON = 40.7812, -73.9665

CONGESTION_START = date(2025, 1, 5)
H3_RES = 8


@dataclass(frozen=True)
class Window:
    """Study window: three recent years of high-volume FHV trips."""

    first_month: str = "2023-11"
    last_month: str = "2026-10"
    # Final eight weeks are held out and touched only once, at the end.
    holdout_weeks: int = 8

    def months(self) -> list[str]:
        y, m = map(int, self.first_month.split("-"))
        ly, lm = map(int, self.last_month.split("-"))
        out = []
        while (y, m) <= (ly, lm):
            out.append(f"{y:04d}-{m:02d}")
            m += 1
            if m == 13:
                y, m = y + 1, 1
        return out


@dataclass(frozen=True)
class ForecastCfg:
    horizons: tuple[int, ...] = tuple(range(1, 25))
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    coverage_target: float = 0.8
    n_backtest_folds: int = 4
    fold_weeks: int = 4
    coldstart_zones: int = 20
    coldstart_days: tuple[int, ...] = (0, 7, 14, 28)


@dataclass(frozen=True)
class Settings:
    window: Window = field(default_factory=Window)
    forecast: ForecastCfg = field(default_factory=ForecastCfg)
    seed: int = 7


SETTINGS = Settings()
