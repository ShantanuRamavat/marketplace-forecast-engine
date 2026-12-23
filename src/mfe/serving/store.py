"""Online feature store for the forecast API.

Same call shape as Feast (``materialize`` / ``get_online_features``), small enough to run
without it: one float32 matrix (horizons x features) per zone, in Redis when ``REDIS_URL`` is
set and in process memory otherwise. Feature definitions for a real Feast deployment are
generated from the same list in features/spec.py (see feature_repo/).

``GuardedStore`` puts a deadline on every read. A slow store is treated as a failed store, and
is then skipped for a few seconds so requests do not queue behind it.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from mfe.features.spec import FEATURES

PREFIX = "mfe:features:hourly:"


class StoreError(RuntimeError):
    pass


def encode(origin: pd.Timestamp, X: np.ndarray) -> bytes:
    head = json.dumps({"origin": origin.isoformat(), "shape": X.shape, "features": FEATURES}).encode()
    return len(head).to_bytes(4, "big") + head + X.astype("<f4").tobytes()


def decode(raw: bytes) -> tuple[pd.Timestamp, np.ndarray]:
    n = int.from_bytes(raw[:4], "big")
    head = json.loads(raw[4:4 + n])
    if head["features"] != FEATURES:
        raise StoreError("stored features do not match this build's feature list")
    return pd.Timestamp(head["origin"]), np.frombuffer(raw[4 + n:], "<f4").reshape(head["shape"])


class MemoryStore:
    name = "memory"

    def __init__(self):
        self._d: dict[int, bytes] = {}

    def materialize(self, origin: pd.Timestamp, by_zone: dict[int, np.ndarray]) -> None:
        self._d = {z: encode(origin, X) for z, X in by_zone.items()}

    def get_online_features(self, zone_id: int) -> tuple[pd.Timestamp, np.ndarray]:
        if zone_id not in self._d:
            raise StoreError(f"no features for zone {zone_id}")
        return decode(self._d[zone_id])


class RedisStore:
    """Minimal Redis client (RESP over a socket): only GET, SET and PING are needed."""

    name = "redis"

    def __init__(self, url: str, timeout_s: float = 0.03, connect_timeout_s: float = 0.5):
        u = urlparse(url)
        self.addr = (u.hostname or "localhost", u.port or 6379)
        self.timeout, self.connect_timeout = timeout_s, connect_timeout_s
        self._local = threading.local()          # one connection per worker thread

    def _conn(self, connect_timeout: float):
        f = getattr(self._local, "f", None)
        if f is None:
            s = socket.create_connection(self.addr, timeout=connect_timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._local.sock, self._local.f = s, s.makefile("rb")
        return self._local.sock, self._local.f

    def close(self) -> None:
        if getattr(self._local, "sock", None) is not None:
            self._local.sock.close()
        self._local.sock = self._local.f = None

    def _call(self, *args: bytes, timeout: float | None = None, connect_timeout: float | None = None):
        timeout = timeout or self.timeout
        try:
            sock, f = self._conn(connect_timeout or timeout)
            sock.settimeout(timeout)
            sock.sendall(b"*%d\r\n" % len(args) + b"".join(b"$%d\r\n%s\r\n" % (len(a), a) for a in args))
            line = f.readline()
            if not line:
                raise ConnectionError("connection closed")
            kind, body = line[:1], line[1:-2]
            if kind == b"-":
                raise StoreError(body.decode())
            if kind == b"$":
                n = int(body)
                return None if n < 0 else f.read(n + 2)[:-2]
            return body
        except (OSError, ValueError) as e:       # includes timeouts and refused connections
            self.close()                          # a late reply must not be read by the next call
            raise StoreError(f"redis: {type(e).__name__}: {e}") from e

    def ping(self) -> bool:
        return self._call(b"PING", timeout=1.0, connect_timeout=self.connect_timeout) == b"PONG"

    def materialize(self, origin: pd.Timestamp, by_zone: dict[int, np.ndarray]) -> None:
        for z, X in by_zone.items():
            self._call(b"SET", f"{PREFIX}{z}".encode(), encode(origin, X), timeout=2.0,
                       connect_timeout=self.connect_timeout)

    def get_online_features(self, zone_id: int) -> tuple[pd.Timestamp, np.ndarray]:
        raw = self._call(b"GET", f"{PREFIX}{zone_id}".encode())
        if raw is None:
            raise StoreError(f"no features for zone {zone_id}")
        return decode(raw)


class GuardedStore:
    """Skips a store for ``retry_after_s`` after a failure or a read slower than the deadline."""

    def __init__(self, store, timeout_s: float = 0.03, retry_after_s: float = 5.0):
        self.store, self.timeout, self.retry_after = store, timeout_s, retry_after_s
        self._down_until = 0.0
        self.last_error: str | None = None

    @property
    def name(self) -> str:
        return self.store.name

    @property
    def healthy(self) -> bool:
        return time.monotonic() >= self._down_until

    def materialize(self, origin, by_zone) -> None:
        self.store.materialize(origin, by_zone)
        self._down_until, self.last_error = 0.0, None

    def get_online_features(self, zone_id: int):
        if not self.healthy:
            raise StoreError(f"skipped after: {self.last_error}")
        t0 = time.monotonic()
        try:
            out = self.store.get_online_features(zone_id)
            if time.monotonic() - t0 > self.timeout * 2:
                raise StoreError(f"slow read: {1000 * (time.monotonic() - t0):.0f} ms")
            self.last_error = None
            return out
        except StoreError as e:
            self.last_error = str(e)
            self._down_until = time.monotonic() + self.retry_after
            raise
