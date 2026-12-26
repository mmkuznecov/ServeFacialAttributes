"""Native inference adapters. Only import optional dependencies on first use."""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .face import Detection, Face, Segmentation
from .registry import Spec


class YuNet:
    def __init__(self, spec, weights):
        self.model = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), 0.7)

    def detect(self, image):
        frame = image
        if max(image.size) > 1280:
            frame = image.copy()
            frame.thumbnail((1280, 1280))
        sx, sy = image.width / frame.width, image.height / frame.height
        self.model.setInputSize(frame.size)
        _, boxes = self.model.detect(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
        if boxes is not None:
            for row in boxes.tolist():
                x, y, w, h = row[:4]
                points = tuple((row[i] * sx, row[i + 1] * sy) for i in range(4, 14, 2))
                yield Detection((x * sx, y * sy, (x + w) * sx, (y + h) * sy), row[-1], points)


class YOLO:
    def __init__(self, spec, weights):
        os.environ["YOLO_AUTOINSTALL"] = "False"
        os.environ["YOLO_OFFLINE"] = "True"
        from ultralytics import YOLO as Model

        self.model = Model(str(weights))
        self.device = None if spec.device == "auto" else spec.device

    def detect(self, image):
        result = self.model(image, verbose=False, device=self.device)[0]
        boxes = result.boxes.cpu()
        points = (
            result.keypoints.xy.cpu().tolist()
            if result.keypoints is not None
            else [()] * len(boxes)
        )
        return [
            Detection(tuple(box), score, tuple((x, y) for x, y in landmarks))
            for box, score, landmarks in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), points, strict=True
            )
        ]


@dataclass
class PerFace:
    function: Callable[[Face], object]

    def predict_batch(self, faces):
        for face in faces:
            try:
                yield self.function(face)
            except ValueError as exc:
                yield exc


def quality(face):
    gray = cv2.cvtColor(np.asarray(face.crop()), cv2.COLOR_RGB2GRAY)
    return {
        "width": gray.shape[1],
        "height": gray.shape[0],
        "mean_luma": float(gray.mean()),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "clipped_fraction": float(((gray <= 2) | (gray >= 253)).mean()),
    }


def segmenter(spec, weights):
    if spec.kind == "dlib":
        from src.handlers.dlib_segmentator_handler.dlib_segmentator import DlibSegmentator

        model = DlibSegmentator(str(weights))
    else:
        from src.handlers.deeplab_segmentator_handler.deeplab_segmentator import (
            FaceSegmentationPredictor,
        )

        model = FaceSegmentationPredictor(str(weights), device(spec))

    def segment(face):
        patch = face.crop()
        if max(patch.size) > 512:
            patch = patch.copy()
            patch.thumbnail((512, 512))
        rgb = np.asarray(patch)
        if spec.kind == "dlib":
            labels = model.segment_face(rgb, (0, 0, patch.width - 1, patch.height - 1))
            return Segmentation(rgb, labels, "dlib81")
        return Segmentation(rgb, model.predict_labels(patch), "celebamask19")

    return PerFace(segment)


def skin(spec, weights):
    from src.handlers.skincolor_handler.skincolor_calculator import SkinColorPredictor

    model = SkinColorPredictor()

    def calculate(face):
        mask = face.results[spec.requires[0]]
        return model.predict(mask.rgb, mask.skin())

    return PerFace(calculate)


def ita(spec, weights):
    from src.handlers.ita_handler.ita_calculator import calc_ita

    def calculate(face):
        mask = face.results[spec.requires[0]]
        nose = mask.rgb[mask.labels == 60]
        return {"ita_value": calc_ita(nose.reshape(1, -1, 3))}

    return PerFace(calculate)


def device(spec):
    import torch

    if spec.device != "auto":
        return torch.device(spec.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Batch:
    spec: Spec
    predict: Callable[[list[Image.Image]], list]

    def predict_batch(self, faces):
        patches, indices = [], []
        results = [None] * len(faces)
        for index, face in enumerate(faces):
            try:
                patches.append(face.crop(self.spec.crop))
            except ValueError as exc:
                results[index] = exc
            else:
                indices.append(index)
        if patches:
            for index, prediction in zip(indices, self.predict(patches), strict=True):
                results[index] = prediction
        return results


def classifier(spec, weights):
    from src.handlers.classifiers_handler.customresnetclassifier import CustomResnetClassifier

    labels = json.loads((weights.parent.parent / "index_to_name.json").read_text())
    mapping = {int(k): v for k, v in labels.items()}
    model = CustomResnetClassifier(
        str(weights), device(spec), len(labels) if len(labels) > 2 else 1
    )
    return Batch(spec, lambda images: model.predict_label(images, mapping))


def headpose(spec, weights):
    from src.handlers.headpose_handler.sixdrepnet360 import HeadPoseEstimator

    model = HeadPoseEstimator(str(weights), device=str(device(spec)))
    return Batch(
        spec,
        lambda images: [
            dict(zip(("pitch", "yaw", "roll"), row, strict=True))
            for row in model.predict(images).tolist()
        ],
    )


def embedding(spec, weights):
    from src.handlers.arcface_handler.arcface_model import ArcfaceModel

    model = ArcfaceModel(str(weights), device=str(device(spec)))
    return Batch(spec, lambda images: model.predict(images).tolist())


def age(spec, weights):
    from src.handlers.mivolo_handler.mi_volo import MiVOLO, age_calculation, prepare_batch

    model = MiVOLO(str(weights), device(spec))
    meta = model.meta
    if meta.with_persons_model or not meta.only_age:
        raise ValueError("expected face-only age checkpoint")

    def predict(images):
        batch = prepare_batch(images, model.device, model.input_size)
        return [
            {"age": age_calculation(v, meta.max_age, meta.min_age, meta.avg_age)}
            for v in model.inference(batch).flatten().tolist()
        ]

    return Batch(spec, predict)


FACTORIES = {
    "yunet": YuNet,
    "yolo": YOLO,
    "quality": lambda spec, path: PerFace(quality),
    "dlib": segmenter,
    "deeplab": segmenter,
    "skin": skin,
    "ita": ita,
    "classifier": classifier,
    "age": age,
    "arcface": embedding,
    "headpose": headpose,
}
