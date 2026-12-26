import base64
import logging
from io import BytesIO
from time import monotonic

import cv2
from PIL import Image, ImageOps
from PIL.Image import open as pillow_open
from pydantic import JsonValue, TypeAdapter

from .face import Analysis, Face, FaceResult, Segmentation
from .registry import Registry, Unavailable

log = logging.getLogger(__name__)
MAX_PIXELS = 12_000_000
MAX_BYTES = 10 * 1024 * 1024
MAX_FACES = 16
result_type = TypeAdapter(JsonValue)


class InvalidImage(ValueError):
    pass


class ImageTooLarge(InvalidImage):
    pass


def decode(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ImageTooLarge("image too large")
    try:
        # Keep the Pillow entry point captured before YOLO patches Image.open to install HEIF plugins.
        with pillow_open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS or max(image.size) > 16384:
                raise ImageTooLarge("pixel limit exceeded")
            if getattr(image, "is_animated", False):
                raise InvalidImage("single frame required")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("pixel limit exceeded") from exc
    except (OSError, SyntaxError, OverflowError) as exc:
        raise InvalidImage("invalid JPEG, PNG or WebP") from exc


def serialize(value):
    if isinstance(value, Segmentation):
        ok, png = cv2.imencode(".png", value.labels)
        if not ok:
            raise ValueError("invalid label map")
        return {
            "schema": value.schema,
            "width": value.labels.shape[1],
            "height": value.labels.shape[0],
            "labels_png": base64.b64encode(png).decode("ascii"),
        }
    return result_type.validate_python(value)


class Pipeline:
    def __init__(self, registry: Registry | None = None):
        self.registry = registry or Registry.load()

    def resolve(self, features=None, profile=None):
        catalog = self.registry.catalog
        if features is not None and profile is not None:
            raise ValueError("use either features or profile")
        if features is None:
            profile = "fast" if profile is None else profile
            if profile not in catalog.profiles:
                raise ValueError("unknown profile")
            features = catalog.profiles[profile]
        requested = list(dict.fromkeys(features))
        catalog.plan(requested)
        return requested

    def _run(self, name, faces):
        spec = self.registry.catalog.models[name]
        ready = []
        for face in faces:
            if any(dep in face.errors for dep in spec.requires):
                face.errors[name] = "dependency_failed"
            else:
                ready.append(face)
        if not ready:
            return
        try:
            outputs = self.registry.predict(name, ready)
        except Unavailable:
            for face in ready:
                face.errors[name] = "unavailable"
            return
        except Exception:
            log.exception("Inference failed for %s", name)
            for face in ready:
                face.errors[name] = "inference_failed"
            return
        for face, output in zip(ready, outputs, strict=True):
            if isinstance(output, ValueError):
                face.errors[name] = "insufficient_data"
            else:
                face.results[name] = output

    def analyze(
        self,
        data: bytes,
        *,
        features=None,
        profile=None,
        max_faces=8,
        deadline: float | None = None,
    ) -> Analysis:
        if not 1 <= max_faces <= MAX_FACES:
            raise ValueError("invalid max_faces")
        requested = self.resolve(features, profile)
        catalog = self.registry.catalog
        plan = catalog.plan(requested)
        image = decode(data)
        detections = self.registry.detect(image)
        faces = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            box = det.clip(*image.size)
            if box is not None:
                faces.append(Face(len(faces), box, det.confidence, det.landmarks, image))
            if len(faces) == max_faces:
                break
        versions = {catalog.detector: catalog.models[catalog.detector].version}
        if faces:
            for name in plan:
                if deadline is not None and monotonic() >= deadline:
                    raise TimeoutError
                self._run(name, faces)
                versions[name] = catalog.models[name].version
        results = []
        for face in faces:
            public = {}
            for name in requested:
                if name in face.results:
                    try:
                        public[name] = serialize(face.results[name])
                    except ValueError:
                        face.errors[name] = "invalid_output"
            results.append(
                FaceResult(
                    face_id=face.face_id,
                    bbox=face.bbox,
                    confidence=face.confidence,
                    landmarks=face.landmarks,
                    results=public,
                    errors=face.errors,
                )
            )
        return Analysis(
            width=image.width,
            height=image.height,
            face_count=len(faces),
            faces=results,
            models=versions,
        )
