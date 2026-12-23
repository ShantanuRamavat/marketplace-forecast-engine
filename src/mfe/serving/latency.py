"""Load test over HTTP. The target comes from configs/slo.yaml, set before the first run.

    python -m mfe.serving.latency --url http://127.0.0.1:8100 --label local_uvicorn
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import threading
import time
from urllib.parse import urlparse

import numpy as np

from mfe.config import REPORTS
from mfe.data.tables import load_zones
from mfe.serving.engine import SLO


def load(url: str, paths: list[str], seconds: float, workers: int) -> dict:
    u = urlparse(url)
    lat: list[float] = []
    bad = [0]
    lock = threading.Lock()
    stop = time.perf_counter() + seconds

    def work(k: int):
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
        mine, errors, i = [], 0, k * 7919
        while time.perf_counter() < stop:
            t0 = time.perf_counter()
            try:
                c.request("GET", paths[i % len(paths)])
                r = c.getresponse()
                r.read()
                errors += r.status != 200
            except OSError:
                errors += 1
                c.close()
            mine.append(time.perf_counter() - t0)
            i += 1
        with lock:
            lat.extend(mine)
            bad[0] += errors

    t0 = time.perf_counter()
    th = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall, ms = time.perf_counter() - t0, 1000 * np.array(lat)
    return {"clients": workers, "requests": len(ms), "errors": bad[0], "rps": len(ms) / wall,
            "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max())}


def cpu_percent() -> float | None:
    """How busy the machine already is, since other jobs slow the service down."""
    try:
        import psutil

        return psutil.cpu_percent(1.0)
    except ImportError:
        return None


def sources(url: str) -> dict[str, float]:
    """Forecasts served so far by source, from /metrics."""
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    c.request("GET", "/metrics")
    text = c.getresponse().read().decode()
    return {k: float(v) for k, v in re.findall(r'mfe_forecast_source_total\{source="(\w+)"\} (\S+)', text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--label", default="local_uvicorn")
    ap.add_argument("--seconds", type=float, default=8)
    a = ap.parse_args()
    cpu = cpu_percent()
    rng = np.random.default_rng(0)
    z = load_zones().zone_id.values
    fc = [f"/forecast?zone_id={i}&horizons=1,2,3,4,5,6" for i in rng.permutation(z)]
    pay = [f"/pay?pu_zone={i}&do_zone={j}&hour={h}" for i, j, h in zip(
        rng.choice(z, 500), rng.choice(z, 500), rng.integers(0, 24, 500))]
    u = urlparse(a.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    c.request("GET", "/health")
    health = json.loads(c.getresponse().read())
    load(a.url, fc, 1, 2)                                    # warm-up, not recorded
    out = {"label": a.label, "slo": SLO["forecast_endpoint"], "feature_store": health["feature_store"],
           "model_version": health["model_version"], "note": "client and server on the same laptop",
           "forecast": [],
           "pay": [load(a.url, pay, a.seconds / 2, w) for w in (1, 4)]}
    for w in (1, 4, 8):
        before = sources(a.url)
        r = load(a.url, fc, a.seconds, w)
        r["served_by"] = {k: int(v - before.get(k, 0)) for k, v in sources(a.url).items()}
        # A fast fallback is not a fast forecast, so its share is reported beside the latency.
        r["fallback_share"] = 1 - r["served_by"].get("model", 0) / max(sum(r["served_by"].values()), 1)
        r["meets_p95_target"] = r["p95_ms"] < SLO["forecast_endpoint"]["p95_ms"]
        out["forecast"].append(r)
    out["machine_cpu_percent_before"] = cpu
    (REPORTS / f"latency_{a.label}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
