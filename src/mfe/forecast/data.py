"""Load the zone x slot demand panel from the warehouse into dense arrays."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, SETTINGS, WAREHOUSE_DB
from mfe.data.tables import load_neighbors, load_zones
from mfe.features.spec import HOURLY, QUARTER, FeatureBuilder, Resolution


def _query(sql: str) -> pd.DataFrame:
    import duckdb  # only needed for the export step

    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def export_panels() -> None:
    """Warehouse marts -> compact wide parquet files used by every model."""
    for table, ts, name in (("fct_zone_hour_demand", "hour_ts", "demand_hourly"),
                            ("fct_zone_15min_demand", "slot_ts", "demand_15min")):
        df = _query(f"select zone_id, {ts} as ts, trips from main.{table}")
        wide = df.pivot(index="ts", columns="zone_id", values="trips").sort_index()
        wide.columns = wide.columns.astype(str)
        wide.astype("float32").to_parquet(PROCESSED / f"{name}.parquet")
        print(f"{name}: {wide.shape[0]} slots x {wide.shape[1]} zones, "
              f"{df.trips.sum() / 1e6:.1f}M trips")


@dataclass
class Panel:
    Y: np.ndarray                 # slots x zones
    slots: pd.DatetimeIndex
    zones: pd.DataFrame           # aligned with Y columns
    adjacency: np.ndarray         # zones x zones, 0/1
    res: Resolution

    def builder(self, Y: np.ndarray | None = None) -> FeatureBuilder:
        return FeatureBuilder(self.Y if Y is None else Y, self.slots, self.zones,
                              self.adjacency, self.res)

    def idx(self, ts) -> int:
        return int(self.slots.get_indexer([pd.Timestamp(ts)])[0])

    @property
    def zone_ids(self) -> np.ndarray:
        return self.zones.zone_id.values


@lru_cache(maxsize=2)
def load_panel(resolution: str = "hourly") -> Panel:
    res = HOURLY if resolution == "hourly" else QUARTER
    name = "demand_hourly" if res is HOURLY else "demand_15min"
    wide = pd.read_parquet(PROCESSED / f"{name}.parquet")
    wide.columns = wide.columns.astype(int)
    zones = load_zones().set_index("zone_id").loc[wide.columns].reset_index()
    nb = load_neighbors()
    pos = {z: i for i, z in enumerate(zones.zone_id)}
    A = np.zeros((len(zones), len(zones)), dtype=np.float32)
    for a, b in zip(nb.zone_id, nb.neighbor_id):
        if a in pos and b in pos:
            A[pos[a], pos[b]] = 1
    return Panel(wide.values.astype(np.float32), pd.DatetimeIndex(wide.index), zones, A, res)


def holdout_start() -> pd.Timestamp:
    """First slot of the final eight weeks, which stay untouched until the end."""
    w = SETTINGS.window
    ly, lm = map(int, w.last_month.split("-"))
    end = pd.Timestamp(ly + (lm == 12), lm % 12 + 1, 1)
    return end - pd.Timedelta(weeks=w.holdout_weeks)


def size_bucket(mean_hourly: np.ndarray) -> np.ndarray:
    bins = [-np.inf, 1, 10, 50, np.inf]
    labels = np.array(["tiny(<1/h)", "small(1-10/h)", "medium(10-50/h)", "large(50+/h)"])
    return labels[np.digitize(mean_hourly, bins[1:-1])]


if __name__ == "__main__":
    export_panels()
