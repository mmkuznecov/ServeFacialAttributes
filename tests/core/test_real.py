import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.analysis.api import create_app
from src.analysis.pipeline import Pipeline

IMAGES = Path("tests/test_images")


@pytest.mark.models
def test_real_detector_and_per_face_masks():
    pipeline = Pipeline()
    if not pipeline.registry.describe()["yunet"]["weights_present"]:
        pytest.skip("download yunet and dlib_face_segmentation for real model tests")
    assert not pipeline.analyze((IMAGES / "no_face.jpg").read_bytes()).faces
    for name, count in {
        "demo.webp": 1,
        "glasses.webp": 1,
        "group.webp": 3,
        "angle.webp": 1,
        "lake.jpg": 0,
    }.items():
        data = (Path("src/web") / name).read_bytes()
        assert len(pipeline.analyze(data).faces) == count, name
    sample = Image.open(IMAGES / "bald.jpg")
    pair = Image.new("RGB", (sample.width * 2, sample.height))
    pair.paste(sample)
    pair.paste(sample, (sample.width, 0))
    buf = BytesIO()
    pair.save(buf, "JPEG")
    faces = pipeline.analyze(buf.getvalue()).faces
    assert len(faces) == 2
    assert all(len(f.landmarks) == 5 and f.confidence > 0.7 for f in faces)
    assert sorted(int(f.bbox[0] >= sample.width) for f in faces) == [0, 1]


@pytest.mark.models
def test_real_skin_http_and_local():
    pipeline = Pipeline()
    for name in ("yunet", "dlib_face_segmentation"):
        if not pipeline.registry.describe()[name]["weights_present"]:
            pytest.skip("download yunet and dlib_face_segmentation for real model tests")
    pytest.importorskip("dlib")
    with TestClient(create_app(pipeline)) as client:
        for filename in ["bald.jpg", "not_bald.jpg"]:
            data = (IMAGES / filename).read_bytes()
            response = client.post(
                "/v1/analyze?profile=skin", content=data, headers={"Content-Type": "image/jpeg"}
            )
            assert response.status_code == 200
            assert response.json() == pipeline.analyze(data, profile="skin").model_dump(mode="json")
            face = response.json()["faces"][0]
            assert face["errors"] == {}
            assert set(face["results"]) == {"quality", "ita", "apparent_skincolor"}
            assert face["results"]["apparent_skincolor"]["usable_pixels"] >= 32
            mask = (
                pipeline.analyze(data, features=["dlib_face_segmentation"])
                .faces[0]
                .results["dlib_face_segmentation"]
            )
            labels = np.asarray(Image.open(BytesIO(base64.b64decode(mask["labels_png"]))))
            assert labels.ndim == 2 and 60 in labels
