"""Internal image coordinates are absolute, half-open xyxy in upright RGB."""

from dataclasses import dataclass, field
from math import ceil, floor, isfinite
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, JsonValue

Box = tuple[int, int, int, int]
Point = tuple[float, float]
Crop = Literal["face", "context", "aligned"]


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    landmarks: tuple[Point, ...] = ()

    def clip(self, width: int, height: int) -> Box | None:
        x, y, right, bottom = self.xyxy
        if not all(map(isfinite, self.xyxy)) or not 0 <= self.confidence <= 1:
            return None
        if right <= x or bottom <= y:
            return None
        box = max(0, floor(x)), max(0, floor(y)), min(width, ceil(right)), min(height, ceil(bottom))
        return box if box[0] < box[2] and box[1] < box[3] else None


@dataclass
class Face:
    face_id: int
    bbox: Box
    confidence: float
    landmarks: tuple[Point, ...]
    image: Image.Image = field(repr=False)
    results: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    _crops: dict[str, Image.Image] = field(default_factory=dict, repr=False)

    def crop(self, variant: Crop = "face") -> Image.Image:
        if variant not in self._crops:
            x, y, r, b = self.bbox
            if variant == "aligned":
                # Rotate around the eye midpoint within the detected rectangle.
                if len(self.landmarks) < 2:
                    raise ValueError("eye landmarks required")
                left, right = sorted(self.landmarks[:2])
                dx, dy = right[0] - left[0], right[1] - left[1]
                if np.hypot(dx, dy) < 1:
                    raise ValueError("coincident eye landmarks")
                center = ((left[0] + right[0]) / 2 - x, (left[1] + right[1]) / 2 - y)
                patch = self.crop().rotate(
                    float(np.degrees(np.arctan2(dy, dx))),
                    center=center,
                    resample=Image.Resampling.BILINEAR,
                )
            else:
                if variant == "context":
                    px, py = (r - x) // 4, (b - y) // 3
                    x, y = max(0, x - px), max(0, y - py)
                    r, b = min(self.image.width, r + px), min(self.image.height, b + py)
                elif variant != "face":
                    raise ValueError("unknown crop")
                patch = self.image.crop((x, y, r, b))
            self._crops[variant] = patch
        return self._crops[variant]


@dataclass(frozen=True)
class Segmentation:
    # The raster spans the exact face box, even when resized for inference.
    rgb: np.ndarray
    labels: np.ndarray
    schema: Literal["dlib81", "celebamask19"]

    def skin(self) -> np.ndarray:
        if self.schema == "dlib81":
            return np.isin(self.labels, (20, 30, 40, 50, 60))
        return self.labels == 1


class FaceResult(BaseModel):
    face_id: int
    bbox: Box
    confidence: float
    landmarks: tuple[Point, ...]
    results: dict[str, JsonValue]
    errors: dict[str, str]


class Analysis(BaseModel):
    width: int
    height: int
    face_count: int
    faces: list[FaceResult]
    models: dict[str, str]
