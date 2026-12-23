"""Readers for the processed zone tables.

Kept apart from zones.py so models and services can load zones without
importing the GIS stack.
"""
from __future__ import annotations

import pandas as pd

from mfe.config import PROCESSED


def load_zones() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "zones.parquet")


def load_neighbors() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "zone_neighbors.parquet")
