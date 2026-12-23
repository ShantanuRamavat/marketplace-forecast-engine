"""Message broker with one interface and two back ends.

Kafka (kafka-python) when ``KAFKA_BOOTSTRAP`` is set, otherwise an in-process queue for tests and
machines without Docker. Both keep order within a partition and pick the partition by key.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, namedtuple

Message = namedtuple("Message", "partition offset timestamp_ms key value")


class InProcessBroker:
    """Thread-safe append-only partition logs."""

    kind = "in-process"

    def __init__(self, partitions: int = 4):
        self.n = partitions
        self.logs: dict[str, list[list[Message]]] = defaultdict(lambda: [[] for _ in range(self.n)])
        self.lock = threading.Lock()

    def create_topic(self, topic: str) -> None:
        self.logs[topic]

    def producer(self) -> "InProcessBroker":
        return self

    def send(self, topic: str, key: int, value: bytes, partition: int | None = None) -> None:
        p = key % self.n if partition is None else partition
        with self.lock:
            log = self.logs[topic][p]
            log.append(Message(p, len(log), int(time.time() * 1000), key, value))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def consume(self, topic: str, timeout_s: float = 10.0, batch: int = 5000):
        """Yield lists of messages until nothing arrives for ``timeout_s``."""
        pos, idle = [0] * self.n, time.time()
        while time.time() - idle < timeout_s:
            got = False
            for p in range(self.n):
                msgs = self.logs[topic][p][pos[p]:pos[p] + batch]
                if msgs:
                    pos[p] += len(msgs)
                    got, idle = True, time.time()
                    yield msgs
            if not got:
                time.sleep(0.005)


class _KafkaProducer:
    def __init__(self, bootstrap: str, partitions: int):
        from kafka import KafkaProducer

        self.n = partitions
        self.errors: list[Exception] = []
        # acks=all: a trip counts as sent only once the broker has stored it.
        self.p = KafkaProducer(bootstrap_servers=bootstrap, acks="all", linger_ms=20,
                               batch_size=128 * 1024, retries=5)

    def send(self, topic, key, value, partition=None):
        p = key % self.n if partition is None else partition
        self.p.send(topic, value=value, key=str(key).encode(), partition=p).add_errback(self.errors.append)

    def flush(self):
        self.p.flush()
        if self.errors:
            raise RuntimeError(f"{len(self.errors)} sends failed: {self.errors[0]}")

    def close(self):
        self.p.close()


class KafkaBroker:
    kind = "kafka"

    def __init__(self, bootstrap: str, partitions: int = 4):
        self.bootstrap, self.n = bootstrap, partitions

    def create_topic(self, topic: str) -> None:
        from kafka.admin import KafkaAdminClient, NewTopic
        from kafka.errors import TopicAlreadyExistsError

        admin = KafkaAdminClient(bootstrap_servers=self.bootstrap)
        try:
            admin.create_topics([NewTopic(topic, num_partitions=self.n, replication_factor=1)])
        except TopicAlreadyExistsError:
            pass
        finally:
            admin.close()

    def producer(self) -> _KafkaProducer:
        return _KafkaProducer(self.bootstrap, self.n)

    def consume(self, topic: str, timeout_s: float = 10.0, batch: int = 5000):
        from kafka import KafkaConsumer, TopicPartition

        c = KafkaConsumer(bootstrap_servers=self.bootstrap, enable_auto_commit=False,
                          auto_offset_reset="earliest", max_partition_fetch_bytes=4 << 20)
        parts = [TopicPartition(topic, i) for i in range(self.n)]
        c.assign(parts)
        c.seek_to_beginning(*parts)
        idle = time.time()
        try:
            while time.time() - idle < timeout_s:
                for tp, recs in c.poll(timeout_ms=200, max_records=batch).items():
                    idle = time.time()
                    yield [Message(tp.partition, r.offset, r.timestamp, int(r.key), r.value)
                           for r in recs]
        finally:
            c.close()


def get_broker(partitions: int = 4):
    boot = os.environ.get("KAFKA_BOOTSTRAP")
    return KafkaBroker(boot, partitions) if boot else InProcessBroker(partitions)
