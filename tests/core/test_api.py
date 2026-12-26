from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient

from src.analysis.api import create_app
from src.analysis.registry import Unavailable


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline)) as client:
        yield client


def post(client, data, **params):
    return client.post(
        "/v1/analyze", content=data, headers={"Content-Type": "image/png"}, params=params
    )


def test_binary_multipart_and_metrics(client, image):
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/v1/models").json()["profiles"]["fast"] == ["quality"]
    a = post(client, image, features="quality", max_faces=1)
    b = client.post("/v1/analyze", files={"image": ("face.png", image)}, data={"max_faces": "1"})
    assert a.status_code == b.status_code == 200
    assert a.json() == b.json() and a.json()["face_count"] == 1
    assert a.headers["cache-control"] == "no-store"
    assert post(client, image, features="missing").json()["faces"][0]["errors"]
    metrics = client.get("/metrics").text
    assert 'face_analysis_seconds_count{status="200"} 3' in metrics
    assert 'face_feature_errors_total{feature="missing",reason="unavailable"} 2' in metrics


@pytest.mark.parametrize(
    "params",
    [
        {"features": "unknown"},
        {"profile": "bad"},
        {"max_faces": 17},
        {"max_faces": 0},
        {"features": "quality", "profile": "fast"},
    ],
)
def test_invalid_options(client, image, params):
    assert post(client, image, **params).status_code == 422


def test_upload_errors_and_release(client, image, monkeypatch):
    assert client.post("/v1/analyze", json={}).status_code == 415
    assert post(client, b"").status_code == 400
    assert client.post("/v1/analyze", files={"wrong": ("x", image)}).status_code == 422
    assert (
        client.post(
            "/v1/analyze", content=b"x", headers={"Content-Type": "multipart/form-data"}
        ).status_code
        == 400
    )
    assert post(client, image).status_code == 200
    monkeypatch.setattr("src.analysis.api.MAX_BYTES", 32)
    assert post(client, image).status_code == 413
    response = client.post(
        "/v1/analyze", content=iter([b"x" * 17, b"y" * 17]), headers={"Content-Type": "image/png"}
    )
    assert response.status_code == 413


def test_auth(pipeline, image):
    with TestClient(create_app(pipeline, token="test")) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/metrics").status_code == 401
        assert post(client, image).status_code == 401
        client.headers["Authorization"] = "Bearer test"
        assert post(client, image).status_code == 200


def test_no_detector(pipeline, image):
    def fail(*args):
        raise Unavailable("private path")

    pipeline.registry.factories["yunet"] = fail
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health/ready").status_code == 503
        out = post(client, image)
        assert out.status_code == 503 and "private" not in out.text


def test_timeout_keeps_worker_slot(pipeline, detector, image, monkeypatch):
    release = Event()
    original = detector.detect

    def slow(im):
        release.wait(3)
        return original(im)

    monkeypatch.setattr(detector, "detect", slow)
    with TestClient(create_app(pipeline, capacity=1, timeout=0.1)) as client:
        try:
            assert post(client, image).status_code == 504
            assert client.get("/v1/resources").json()["active"] == 1
            busy = post(client, image)
            assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
            assert client.get("/health/live").status_code == 200
        finally:
            release.set()
        for _ in range(100):
            if post(client, image).status_code == 200:
                break
            sleep(0.01)
        else:
            pytest.fail("slot not released")


def test_detector_failure_does_not_leak_internal_detail(client, detector, image, monkeypatch):
    def fail(im):
        raise RuntimeError("internal weight path")

    monkeypatch.setattr(detector, "detect", fail)
    response = post(client, image)
    assert response.status_code == 500 and "weight" not in response.text


def test_profiles(client):
    assert client.get("/v1/profiles").json() == {"fast": ["quality"]}
