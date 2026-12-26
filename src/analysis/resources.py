"""Small, process-local time series. Only the ASGI event loop mutates the monitor."""

import asyncio
import logging
import math
import sys
from collections import deque
from time import monotonic, time

import psutil
from prometheus_client import CollectorRegistry, Gauge
from pydantic import BaseModel

log = logging.getLogger(__name__)


class Sample(BaseModel):
    timestamp: float
    cpu_percent: float
    rss_bytes: int
    threads: int
    requests: int
    last_ms: float | None
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None


class ResourceReport(BaseModel):
    current: Sample
    history: list[Sample]
    uptime_seconds: int
    peak_rss_bytes: int
    active: int
    capacity: int
    requests: int
    failures: int
    p95_ms: float | None
    last_ms: float | None


def cuda_memory() -> tuple[int | None, int | None]:
    # Observing a CPU service must not import torch or initialize a GPU context.
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is None or not cuda.is_initialized():
        return None, None
    devices = range(cuda.device_count())
    return sum(cuda.memory_allocated(i) for i in devices), sum(
        cuda.memory_reserved(i) for i in devices
    )


class ResourceMonitor:
    def __init__(self, capacity: int, metrics: CollectorRegistry):
        self.capacity = capacity
        self.active = self.requests = self.failures = self.peak_rss = 0
        self.history = deque(maxlen=60)
        self.latencies = deque(maxlen=100)
        for name, help_text, getter in (
            ("cpu_percent", "Process CPU usage, 100 per core", lambda: self.current.cpu_percent),
            ("resident_memory_bytes", "Process RSS", lambda: self.current.rss_bytes),
            ("peak_rss_bytes", "Maximum sampled process RSS", lambda: self.peak_rss),
            ("threads", "OS threads in this process", lambda: self.current.threads),
            ("active", "Occupied admission slots", lambda: self.active),
            ("capacity", "Maximum concurrent analyses", lambda: self.capacity),
            (
                "cuda_allocated_bytes",
                "PyTorch CUDA allocations, NaN when inactive",
                lambda: (
                    self.current.cuda_allocated_bytes
                    if self.current.cuda_allocated_bytes is not None
                    else math.nan
                ),
            ),
            (
                "cuda_reserved_bytes",
                "PyTorch CUDA reservations, NaN when inactive",
                lambda: (
                    self.current.cuda_reserved_bytes
                    if self.current.cuda_reserved_bytes is not None
                    else math.nan
                ),
            ),
        ):
            Gauge(f"face_process_{name}", help_text, registry=metrics).set_function(getter)

    def start(self):
        self.process = psutil.Process()
        self.history.clear()
        self.started = self.previous_time = monotonic()
        self.previous_cpu = 0
        self.sample()

    def cpu_seconds(self):
        cpu = self.process.cpu_times()
        return cpu.user + cpu.system

    def sample(self):
        now = monotonic()
        cpu = self.cpu_seconds()
        delta = now - self.previous_time
        usage = 100 * (cpu - self.previous_cpu) / delta if self.history and delta > 0 else 0
        self.previous_time, self.previous_cpu = now, cpu
        allocated, reserved = cuda_memory()
        self.current = Sample(
            timestamp=time(),
            cpu_percent=round(max(0, usage), 2),
            rss_bytes=self.process.memory_info().rss,
            threads=self.process.num_threads(),
            requests=self.requests,
            last_ms=self.latencies[-1] if self.latencies else None,
            cuda_allocated_bytes=allocated,
            cuda_reserved_bytes=reserved,
        )
        self.peak_rss = max(self.peak_rss, self.current.rss_bytes)
        self.history.append(self.current)

    async def run(self):
        while True:
            await asyncio.sleep(1)
            try:
                self.sample()
            except (psutil.Error, RuntimeError):
                log.exception("Could not sample process resources")

    def record(self, status: int, elapsed: float):
        self.requests += 1
        if status == 200:
            self.latencies.append(round(elapsed * 1000, 2))
        else:
            self.failures += 1

    def report(self):
        samples = sorted(self.latencies)
        return ResourceReport(
            current=self.current,
            history=list(self.history),
            uptime_seconds=int(monotonic() - self.started),
            peak_rss_bytes=self.peak_rss,
            active=self.active,
            capacity=self.capacity,
            requests=self.requests,
            failures=self.failures,
            p95_ms=samples[math.ceil(0.95 * len(samples)) - 1] if samples else None,
            last_ms=self.latencies[-1] if samples else None,
        )
