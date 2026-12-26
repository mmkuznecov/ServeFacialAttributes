from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from src.analysis.adapters import FACTORIES
from src.analysis.face import Detection
from src.analysis.pipeline import Pipeline
from src.analysis.registry import Catalog, Registry, Spec

IMAGES = Path("tests/test_images")


@pytest.fixture
def image():
    img = Image.new("RGB", (100, 80))
    img.paste("red", (0, 0, 40, 80))
    img.paste("green", (60, 0, 100, 80))
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class Detector:
    def __init__(self):
        self.calls = 0
        self.boxes = [
            Detection((60, 0, 120, 100), 0.8, ((67, 10), (88, 10))),
            Detection((-8, -5, 40, 80), 0.9, ((10, 15), (30, 20))),
            Detection((0, 0, 0, 1), 0.99),
            Detection((120, 100, 160, 180), 0.85),
        ]

    def detect(self, image):
        self.calls += 1
        return self.boxes


@pytest.fixture
def detector():
    return Detector()


@pytest.fixture
def pipeline(tmp_path, detector):
    catalog = Catalog(
        detector="detector",
        profiles={"fast": ["quality"]},
        models={
            "detector": Spec(kind="yunet"),
            "quality": Spec(kind="quality"),
            "missing": Spec(kind="classifier", weights="not-here.pth"),
            "dependent": Spec(kind="quality", requires=["missing"]),
        },
    )
    return Pipeline(Registry(catalog, tmp_path, {**FACTORIES, "yunet": lambda *_: detector}))
