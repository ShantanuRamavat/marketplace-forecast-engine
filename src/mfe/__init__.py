"""Marketplace forecast-then-optimize engine.

Importing this package pins every cache and temp directory used by the
scientific stack to the project folder, so nothing is written to the
system drive's home directory.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CACHE = PROJECT_ROOT / ".cache"
_TMP = PROJECT_ROOT / ".tmp"
for _d in (_CACHE, _TMP):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(_TMP))
os.environ.setdefault("TEMP", str(_TMP))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))
os.environ.setdefault("PYTENSOR_FLAGS", f"base_compiledir={(_CACHE / 'pytensor').as_posix()}")
os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))
os.environ.setdefault("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())
os.environ.setdefault("PIP_CACHE_DIR", str(_CACHE / "pip"))
tempfile.tempdir = str(_TMP)

__version__ = "0.1.0"
