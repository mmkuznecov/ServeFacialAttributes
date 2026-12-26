"""Declarative model graph. Factories and weight paths come from deployment, never HTTP."""

import hashlib
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Protocol

import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .face import Crop, Detection, Face

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "models/registry.yaml"
DETECTORS = {"yunet", "yolo"}


class Detector(Protocol):
    def detect(self, image: Image.Image) -> Iterable[Detection]: ...


class FaceModel(Protocol):
    def predict_batch(self, faces: list[Face]) -> Iterable[Any]: ...


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: str
    version: str = "1.0"
    weights: Path | None = None
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    url: str | None = None
    crop: Crop = "face"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    requires: tuple[str, ...] = ()


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    detector: str
    models: dict[str, Spec]
    profiles: dict[str, list[str]]

    @model_validator(mode="after")
    def validate_graph(self):
        if self.detector not in self.models or self.models[self.detector].kind not in DETECTORS:
            raise ValueError("invalid detector")
        for name, spec in self.models.items():
            if spec.url and not (spec.weights and spec.sha256 and spec.url.startswith("https://")):
                raise ValueError(f"{name}: downloads require HTTPS, path and sha256")
            if spec.kind in DETECTORS:
                if spec.requires:
                    raise ValueError("detector cannot depend on a face")
                continue
            self.plan([name])
            if spec.kind in {"ita", "skin"}:
                valid = {"dlib"} if spec.kind == "ita" else {"dlib", "deeplab"}
                if len(spec.requires) != 1 or self.models[spec.requires[0]].kind not in valid:
                    raise ValueError(f"invalid segmentation dependency for {name}")
        for profile in self.profiles.values():
            self.plan(profile)
        return self

    def plan(self, features: Sequence[str]) -> list[str]:
        ordered = []
        active = set()

        def add(name: str):
            if name not in self.models or self.models[name].kind in DETECTORS:
                raise ValueError(f"Unknown face feature: {name}")
            if name in active:
                raise ValueError(f"Cyclic dependency: {name}")
            if name in ordered:
                return
            active.add(name)
            for dep in self.models[name].requires:
                add(dep)
            active.remove(name)
            ordered.append(name)

        for name in features:
            add(name)
        return ordered

    @classmethod
    def read(cls, path: Path):
        return cls.model_validate(yaml.safe_load(path.read_text()))


class Unavailable(RuntimeError):
    pass


def verify(path: Path, sha256: str | None) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    if sha256 is None:
        return True
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == sha256


Factory = Callable[[Spec, Path | None], Detector | FaceModel]


class Registry:
    def __init__(self, catalog: Catalog, root: Path, factories: dict[str, Factory]):
        self.catalog = catalog
        self.root = root
        self.factories = factories
        self._instances = {}
        self._locks = {key: Lock() for key in catalog.models}
        for spec in catalog.models.values():
            if spec.kind not in factories:
                raise ValueError(f"Unknown adapter: {spec.kind}")

    @classmethod
    def load(cls, path: Path | None = None):
        from .adapters import FACTORIES

        path = path or Path(os.getenv("FACE_CONFIG", DEFAULT_CONFIG))
        catalog = Catalog.read(path)
        if detector := os.getenv("FACE_DETECTOR"):
            catalog = Catalog.model_validate({**catalog.model_dump(), "detector": detector})
        return cls(catalog, path.parent, FACTORIES.copy())

    def _load(self, name: str):
        if name not in self._instances:
            spec = self.catalog.models[name]
            weights = self.root / spec.weights if spec.weights else None
            if weights and not verify(weights, spec.sha256):
                raise Unavailable(f"{name}: missing or invalid weights")
            try:
                self._instances[name] = self.factories[spec.kind](spec, weights)
            except ImportError as exc:
                raise Unavailable(f"{name}: missing optional library") from exc
        return self._instances[name]

    def warmup(self, name: str):
        with self._locks[name]:
            self._load(name)

    def detect(self, image: Image.Image):
        name = self.catalog.detector
        with self._locks[name]:
            return list(self._load(name).detect(image))

    def predict(self, name: str, faces: list[Face]):
        # OpenCV and some PyTorch predictors mutate state on each forward call.
        with self._locks[name]:
            results = list(self._load(name).predict_batch(faces))
        if len(results) != len(faces):
            raise RuntimeError("unexpected batch size")
        return results

    def describe(self):
        return {
            name: {
                "kind": spec.kind,
                "version": spec.version,
                "requires": spec.requires,
                "crop": spec.crop,
                "device": spec.device,
                "loaded": name in self._instances,
                "weights_present": not spec.weights or (self.root / spec.weights).is_file(),
            }
            for name, spec in self.catalog.models.items()
        }
