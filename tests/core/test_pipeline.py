import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.analysis.adapters import Batch, PerFace
from src.analysis.face import Detection, Segmentation
from src.analysis.pipeline import ImageTooLarge, InvalidImage, decode
from src.analysis.registry import Catalog, Spec


def test_batch_crops_and_one_detection(pipeline, detector, image):
    batches = []

    def predict(images):
        batches.append(len(images))
        return [list(im.getpixel((0, 0))) for im in images]

    pipeline.registry.factories["quality"] = lambda spec, path: Batch(spec, predict)
    result = pipeline.analyze(image, features=["quality", "quality"])
    assert batches == [2] and detector.calls == 1
    assert [f.bbox for f in result.faces] == [(0, 0, 40, 80), (60, 0, 100, 80)]
    assert [f.results["quality"] for f in result.faces] == [[255, 0, 0], [0, 128, 0]]
    assert result.faces[0].landmarks == detector.boxes[1].landmarks
    assert [f.face_id for f in result.faces] == [0, 1]


def test_cropped_views_cached(pipeline, image):
    def check(face):
        assert face.crop() is face.crop()
        assert face.crop("context").size == (50, 80)
        assert face.crop("aligned").size == (40, 80)
        return True

    pipeline.registry.factories["quality"] = lambda *_: PerFace(check)
    assert pipeline.analyze(image, max_faces=1).faces[0].results == {"quality": True}


def test_empty_frame_skips_all_features(pipeline, detector, image):
    detector.boxes = []
    out = pipeline.analyze(image, features=["missing"])
    assert out.face_count == 0 and out.faces == []
    assert out.models == {"detector": "1.0"}


def test_partial_error_and_dependencies(pipeline, image):
    out = pipeline.analyze(image, features=["dependent", "quality"])
    for face in out.faces:
        assert face.errors == {"missing": "unavailable", "dependent": "dependency_failed"}
        assert face.results["quality"]["width"] == 40


def test_batch_mismatch_never_reassigns_results(pipeline, image):
    pipeline.registry.factories["quality"] = lambda spec, _: Batch(spec, lambda faces: [42])
    assert all(f.errors == {"quality": "inference_failed"} for f in pipeline.analyze(image).faces)


def test_derived_mask_only_serialized_when_requested(pipeline, image):
    def segment(face):
        rgb = np.array(face.crop())
        labels = np.full(rgb.shape[:2], 1 if face.face_id == 0 else 0, np.uint8)
        return Segmentation(rgb, labels, "celebamask19")

    pipeline.registry.factories["quality"] = lambda *_: PerFace(segment)
    result = pipeline.analyze(image)
    for face in result.faces:
        mask = face.results["quality"]
        labels = np.array(Image.open(BytesIO(base64.b64decode(mask["labels_png"]))))
        assert labels.shape == (80, 40) and np.all(labels == 1 - face.face_id)


@pytest.mark.parametrize("dependencies", [("a",), ("b",), ("missing",)])
def test_invalid_graph(dependencies):
    with pytest.raises(ValueError):
        Catalog(
            detector="d",
            profiles={},
            models={
                "d": Spec(kind="yunet"),
                "a": Spec(kind="quality", requires=dependencies),
                "b": Spec(kind="quality", requires=["a"]),
            },
        )


@pytest.mark.parametrize("mode", ["L", "RGBA", "RGB"])
def test_decode_rotates_to_upright_rgb(mode):
    stream = BytesIO()
    info = Image.Exif()
    info[274] = 6
    Image.new(mode, (8, 4)).save(stream, "PNG", exif=info)
    img = decode(stream.getvalue())
    assert img.size == (4, 8) and img.mode == "RGB"


def test_decode_limits(image, monkeypatch):
    with pytest.raises(InvalidImage):
        decode(b"not an image")
    monkeypatch.setattr("src.analysis.pipeline.MAX_PIXELS", 7999)
    with pytest.raises(ImageTooLarge):
        decode(image)


def test_invalid_detections():
    for box in [(1, 1, 0, 0), (0, 1, float("nan"), 3), (10, 10, 11, 11)]:
        assert Detection(box, 0.9).clip(10, 10) is None


def test_missing_eyes_only_skips_affected_face(pipeline, detector, image):
    detector.boxes[0] = Detection((60, 0, 100, 80), 0.8)
    spec = Spec(kind="quality", crop="aligned")
    pipeline.registry.factories["quality"] = lambda *_: Batch(
        spec, lambda patches: [42] * len(patches)
    )
    a, b = pipeline.analyze(image).faces
    assert a.results == {"quality": 42}
    assert b.errors == {"quality": "insufficient_data"}


def test_shared_dependency_runs_once_and_is_hidden(pipeline, image):
    calls = []

    def segment(face):
        calls.append(face.face_id)
        rgb = np.full((20, 20, 3), [190, 130, 100], np.uint8)
        return Segmentation(rgb, np.full((20, 20), 60, np.uint8), "dlib81")

    catalog = Catalog(
        detector="detector",
        profiles={"fast": ["ita", "skin"]},
        models={
            "detector": Spec(kind="yunet"),
            "mask": Spec(kind="dlib"),
            "ita": Spec(kind="ita", requires=["mask"]),
            "skin": Spec(kind="skin", requires=["mask"]),
        },
    )
    from src.analysis.registry import Registry

    pipeline.registry = Registry(
        catalog,
        pipeline.registry.root,
        {**pipeline.registry.factories, "dlib": lambda *_: PerFace(segment)},
    )
    output = pipeline.analyze(image)
    assert calls == [0, 1]
    for face in output.faces:
        assert set(face.results) == {"ita", "skin"} and face.errors == {}
