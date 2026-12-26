"""HTTP integration with real public checkpoints and both detector backends."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.analysis.api import create_app
from src.analysis.pipeline import Pipeline

GALLERY = Path("src/web")


@pytest.mark.models
@pytest.mark.parametrize("detector", ["yunet", "face_detection"])
def test_public_models(monkeypatch, detector):
    monkeypatch.setenv("FACE_DETECTOR", detector)
    pipeline = Pipeline()
    catalog = pipeline.registry.describe()
    required = (detector, "dlib_face_segmentation", "headpose", "age", "arcface")
    if missing := [name for name in required if not catalog[name]["weights_present"]]:
        pytest.skip(f"run python -m utils.download --all-pinned for {missing}")
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health/ready").is_success
        invalid = client.post(
            "/v1/analyze", content=b"invalid", headers={"Content-Type": "image/jpeg"}
        )
        assert invalid.status_code == 400
        assert client.get("/v1/models").json()["detector"] == detector
        for filename, count in (
            ("group.webp", 3),
            ("demo.webp", 1),
            ("glasses.webp", 1),
            ("angle.webp", 1),
            ("lake.jpg", 0),
        ):
            response = client.post(
                "/v1/analyze",
                params={"features": "age,headpose,arcface,quality,apparent_skincolor,ita"},
                content=(GALLERY / filename).read_bytes(),
                headers={"Content-Type": "application/octet-stream"},
            )
            assert response.is_success, response.text[:150]
            data = response.json()
            assert data["face_count"] == count, filename
            assert detector in data["models"]
            for face in data["faces"]:
                assert not face["errors"], (filename, face["errors"])
                assert len(face["landmarks"]) == 5
                left, right = sorted(face["landmarks"][:2])
                assert left[0] < right[0]
                results = face["results"]
                assert len(results["arcface"]) == 512
                assert np.isfinite(results["arcface"]).all()
                assert 0 < results["age"]["age"] < 120
                assert all(abs(v) <= 180 for v in results["headpose"].values())
                assert results["apparent_skincolor"]["usable_pixels"] > 0
                assert np.isfinite(results["ita"]["ita_value"])
            if count > 1:
                assert not np.allclose(*(face["results"]["arcface"] for face in data["faces"][:2]))
