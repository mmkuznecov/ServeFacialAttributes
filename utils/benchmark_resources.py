"""Measure one isolated local Uvicorn worker per profile (Linux/macOS)."""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep

import httpx
import psutil


@contextmanager
def worker(concurrency):
    env = dict(os.environ, FACE_CAPACITY=str(concurrency))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    headers = {}
    if key := env.get("FACE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        fd = sock.fileno()
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "src.analysis.api:app",
            "--fd",
            str(fd),
            "--no-access-log",
            "--log-level",
            "warning",
        ]
        server = subprocess.Popen(cmd, pass_fds=(fd,), env=env)
        try:
            with httpx.Client(base_url=url, trust_env=False, timeout=60, headers=headers) as client:
                for _ in range(300):
                    if server.poll() is not None:
                        raise RuntimeError("Uvicorn stopped during startup")
                    try:
                        client.get("/health/ready", timeout=1).raise_for_status()
                        break
                    except httpx.TransportError:
                        sleep(0.1)
                else:
                    raise TimeoutError("Uvicorn did not start")
                yield client, psutil.Process(server.pid)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def benchmark(profile, image, requests, concurrency):
    with worker(concurrency) as (client, process):

        def analyze():
            start = perf_counter()
            response = client.post(
                "/v1/analyze",
                params={"profile": profile},
                content=image,
                headers={"Content-Type": "application/octet-stream"},
            )
            elapsed = perf_counter() - start
            faces = response.raise_for_status().json()["faces"]
            if not faces or any(f["errors"] for f in faces):
                raise RuntimeError(
                    f"Expected successful faces for {profile}: {[f['errors'] for f in faces]}"
                )
            return elapsed * 1000

        def rss():
            return round(process.memory_info().rss / 2**20, 1)

        idle_cpu = process.cpu_percent(interval=1)
        initial = rss()
        first_ms = analyze()
        warm = peak = rss()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            process.cpu_percent()
            start = perf_counter()
            pending = jobs = [pool.submit(analyze) for _ in range(requests)]
            while pending:
                _, pending = wait(pending, timeout=0.02)
                peak = max(peak, rss())
            elapsed = perf_counter() - start
            cpu = process.cpu_percent()
            latencies = sorted(job.result() for job in jobs)
        return {
            "profile": profile,
            "requests": requests,
            "concurrency": concurrency,
            "idle_cpu_percent": idle_cpu,
            "load_cpu_percent": cpu,
            "idle_rss_mib": initial,
            "warm_rss_mib": warm,
            "load_peak_rss_mib": peak,
            "first_ms": round(first_ms, 1),
            "p50_ms": round(latencies[math.ceil(0.50 * requests) - 1], 1),
            "p95_ms": round(latencies[math.ceil(0.95 * requests) - 1], 1),
            "requests_per_second": round(requests / elapsed, 2),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", default=["fast"])
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--image", type=Path, default=Path("src/web/demo.webp"))
    args = parser.parse_args()
    if not 1 <= args.concurrency <= args.requests:
        parser.error("require 1 <= concurrency <= requests")
    image = args.image.read_bytes()
    for profile in args.profiles:
        print(json.dumps(benchmark(profile, image, args.requests, args.concurrency)), flush=True)
