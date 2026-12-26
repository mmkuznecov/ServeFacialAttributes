import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from src.analysis import resources
from src.analysis.api import create_app


def test_dashboard_and_resources(pipeline, image):
    with TestClient(create_app(pipeline, token="test", capacity=3)) as client:
        page = client.get("/")
        assert page.status_code == 200 and "/ui/app.js" in page.text
        for name in (
            "app.js",
            "style.css",
            "mark.svg",
            "demo.webp",
            "glasses.webp",
            "group.webp",
            "angle.webp",
            "lake.jpg",
        ):
            assert client.get(f"/ui/{name}").status_code == 200
        assert client.get("/v1/resources").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        initial = client.get("/v1/resources").json()
        assert initial["requests"] == 0 and initial["p95_ms"] is None
        assert initial["capacity"] == 3 and initial["active"] == 0
        assert initial["current"]["rss_bytes"] > 0
        assert initial["current"]["threads"] > 0
        assert client.post("/v1/analyze", files={"image": image}).status_code == 200
        assert client.post("/v1/analyze", json={}).status_code == 415
        response = client.get("/v1/resources")
        assert response.headers["cache-control"] == "no-store"
        data = response.json()
        assert data["requests"] == 2 and data["failures"] == 1
        assert data["active"] == 0
        assert data["last_ms"] == data["p95_ms"] > 0
        assert data["peak_rss_bytes"] >= data["current"]["rss_bytes"]
        metrics = client.get("/metrics").text
        assert "face_process_resident_memory_bytes " in metrics
        assert "face_process_capacity 3.0" in metrics
        assert "face_process_cpu_percent " in metrics


def test_bounded_history_and_per_core_usage(monkeypatch):
    monitor = resources.ResourceMonitor(2, CollectorRegistry())
    monitor.start()
    start, cpu = monitor.previous_time, monitor.previous_cpu
    for i in range(1, 121):
        monkeypatch.setattr(resources, "monotonic", lambda: start + i)
        monkeypatch.setattr(monitor, "cpu_seconds", lambda: cpu + i * 1.5)
        monitor.record(200, i / 1000)
        monitor.sample()
    monitor.record(504, 1)
    report = monitor.report()
    assert len(report.history) == 60 and report.history[0].requests == 61
    assert report.current.cpu_percent == 150
    assert report.p95_ms == 115 and report.last_ms == 120
    assert report.failures == 1 and report.requests == 121


def test_cuda_memory_only_when_initialized(monkeypatch):
    cuda = SimpleNamespace(is_initialized=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert resources.cuda_memory() == (None, None)
    cuda.is_initialized = lambda: True
    cuda.device_count = lambda: 2
    cuda.memory_allocated = lambda i: 10 + i
    cuda.memory_reserved = lambda i: 20 + i
    assert resources.cuda_memory() == (21, 41)
