"""Replay one real day of trips through the broker and keep a live forecast up to date.

Producer: one message per trip, in request-time order, keyed by pickup zone.
Consumer: counts trips per zone and hour. An hour is closed once every partition has moved past
it; the LiveCorrector then updates the remaining hours and writes corrections.json.

    python -m mfe.streaming.replay --extract --day 2026-08-15
    KAFKA_BOOTSTRAP=localhost:19092 python -m mfe.streaming.replay --day 2026-08-15 --speed 1440
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import struct
import threading
import time

import numpy as np
import pandas as pd

from mfe.config import PROCESSED, RAW, REPORTS
from mfe.forecast.data import holdout_start
from mfe.streaming.broker import get_broker
from mfe.streaming.corrector import LiveCorrector

LIVE_DIR = PROCESSED / "live"
EVENT = struct.Struct("<HI")      # pickup zone, seconds since midnight
END = 0                           # zone 0 marks the end of a partition


def day_file(day: str):
    return LIVE_DIR / f"trips_{day}.parquet"


def extract(day: str) -> int:
    """Copy one day of clean trips (same quality rules as the warehouse) out of the raw file."""
    import duckdb

    if pd.Timestamp(day) >= holdout_start():
        raise ValueError("day is inside the holdout")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    src = (RAW / "fhvhv" / f"fhvhv_tripdata_{day[:7]}.parquet").as_posix()
    con = duckdb.connect()
    con.execute("set threads=3; set memory_limit='1GB'")
    df = con.execute(f"""
        select PULocationID::int as zone_id, request_datetime as request_ts from read_parquet('{src}')
        where request_datetime >= timestamp '{day}' and request_datetime < timestamp '{day}' + interval 1 day
          and trip_time > 0 and trip_time <= 6 * 3600 and trip_miles between 0 and 200
          and not (trip_miles > 0.5 and trip_miles / trip_time * 3600 > 90)
          and PULocationID between 1 and 263 and DOLocationID between 1 and 265
        order by request_datetime""").df()
    df.to_parquet(day_file(day), index=False)
    return len(df)


def produce(broker, topic: str, day: str, speed: float, result=None) -> None:
    """speed: event seconds per wall second; 0 sends as fast as possible."""
    df = pd.read_parquet(day_file(day))
    zone = df.zone_id.to_numpy().tolist()
    sec = ((df.request_ts - pd.Timestamp(day)).dt.total_seconds()).astype(int).to_numpy().tolist()
    prod = broker.producer()
    t0 = time.perf_counter()
    for i, (z, s) in enumerate(zip(zone, sec)):
        if speed and i % 200 == 0:
            wait = s / speed - (time.perf_counter() - t0)
            if wait > 0.002:
                time.sleep(wait)
        prod.send(topic, z, EVENT.pack(z, s))
    prod.flush()
    for p in range(broker.n):
        prod.send(topic, 0, EVENT.pack(END, 86400), partition=p)
    prod.flush()
    prod.close()
    if result is not None:
        result.put({"messages": len(zone), "seconds": time.perf_counter() - t0})


def consume(broker, topic: str, on_hour=None) -> dict:
    """Count trips per hour and zone; call ``on_hour(hour, counts)`` as each hour closes."""
    counts = np.zeros((24, 264), dtype=np.int64)
    mark, seen_offset = [-1] * broker.n, [-1] * broker.n
    n = dup = closed = 0
    lag, t_first, t_last = [], None, None
    for msgs in broker.consume(topic):
        now = time.time() * 1000
        t_first = t_first or time.perf_counter()
        fresh = [m for m in msgs if m.offset > seen_offset[m.partition]]
        dup += len(msgs) - len(fresh)            # redelivered messages must not be counted twice
        if not fresh:
            continue
        p = fresh[-1].partition
        seen_offset[p] = fresh[-1].offset
        ev = np.frombuffer(b"".join(m.value for m in fresh), dtype=[("z", "<u2"), ("s", "<u4")])
        real = ev[ev["z"] != END]
        np.add.at(counts, (real["s"] // 3600, real["z"]), 1)
        n += len(real)
        lag.append(now - fresh[0].timestamp_ms)  # oldest message in the batch
        mark[p] = int(ev["s"][-1])
        t_last = time.perf_counter()
        while closed < 24 and min(mark) >= (closed + 1) * 3600:
            if on_hour:
                on_hour(closed, counts[closed, 1:])
            closed += 1
        if min(mark) >= 86400:
            break
    return {"messages": n, "redelivered": dup, "hours_closed": closed, "counts": counts,
            "seconds": (t_last or 0) - (t_first or 0), "lag_ms": np.array(lag)}


def replay(day: str, speed: float, on_hour=None) -> dict:
    broker = get_broker()
    topic = f"trips-{day}-{int(time.time())}"
    broker.create_topic(topic)
    if broker.kind == "kafka":        # separate process, so producer and consumer do not share a GIL
        q = mp.Queue()
        worker = mp.Process(target=produce, args=(broker, topic, day, speed, q))
    else:
        import queue

        q = queue.Queue()
        worker = threading.Thread(target=produce, args=(broker, topic, day, speed, q))
    worker.start()
    r = consume(broker, topic, on_hour)
    worker.join(30)
    sent = q.get(timeout=5)
    sent_counts = pd.read_parquet(day_file(day))
    truth = np.zeros((24, 264), dtype=np.int64)
    np.add.at(truth, (sent_counts.request_ts.dt.hour, sent_counts.zone_id), 1)
    wide = pd.read_parquet(PROCESSED / "demand_hourly.parquet",
                           filters=[("ts", ">=", pd.Timestamp(day)),
                                    ("ts", "<", pd.Timestamp(day) + pd.Timedelta(days=1))])
    warehouse = np.zeros_like(truth)
    warehouse[:, wide.columns.astype(int)] = wide.values
    return {"broker": broker.kind, "topic": topic, "partitions": broker.n,
            "target_speed": speed or "unthrottled",
            "messages_sent": sent["messages"], "messages_counted": r["messages"],
            "redelivered": r["redelivered"], "hours_closed": r["hours_closed"],
            "counts_match_source": bool((r["counts"] == truth).all()),
            "counts_match_warehouse": bool((r["counts"] == warehouse).all()),
            "producer_seconds": sent["seconds"], "consumer_seconds": r["seconds"],
            "messages_per_second": r["messages"] / max(r["seconds"], 1e-9),
            "speed_up_vs_real_time": 86400 / max(r["seconds"], 1e-9),
            "batch_lag_ms": {f"p{q}": float(np.percentile(r["lag_ms"], q)) for q in (50, 95, 100)}}


def live_updates(day: str):
    """Hour-close callback that corrects the 06:00 forecast and publishes factors."""
    from mfe.streaming.live import load_days, load_params

    d = load_days(None, day)
    corr = LiveCorrector(d.zone_ids, d.boroughs, load_params())
    log = []

    def on_hour(hour: int, counts: np.ndarray) -> None:
        h = hour - 6                       # the 06:00 origin's first target is 07:00
        if not 1 <= h <= 17:
            return
        t = time.perf_counter()
        actual = counts[d.zone_ids - 1]
        f = d.F[0, h - 1]
        corr.update(actual, f, as_of=pd.Timestamp(day) + pd.Timedelta(hours=hour + 1))
        corr.write()
        log.append({"hour_closed": hour, "actual_trips": int(actual.sum()),
                    "morning_forecast": float(f.sum()),
                    "city_factor_next_hour": float((corr.correct(f, 1)).sum() / f.sum()),
                    "update_ms": 1000 * (time.perf_counter() - t)})
    return on_hour, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--speed", type=float, nargs="*", default=[0])
    a = ap.parse_args()
    if a.extract:
        print(f"{extract(a.day):,} trips on {a.day}")
        return
    runs = []
    for s in a.speed:
        on_hour, log = live_updates(a.day)
        runs.append({**replay(a.day, s, on_hour), "live_updates": log})
        print(json.dumps({k: v for k, v in runs[-1].items() if k != "live_updates"}, indent=1), flush=True)
    if runs[0]["broker"] == "kafka":
        (REPORTS / "kafka_replay.json").write_text(json.dumps({"day": a.day, "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
