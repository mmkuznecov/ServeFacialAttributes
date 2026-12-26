from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import httpx
import pytest

from src.analysis.registry import Spec
from utils.download import download


def test_atomic_download(tmp_path):
    spec = Spec(
        kind="yunet",
        weights="nested/network.onnx",
        url="https://test.invalid/weights",
        sha256=sha256(b"correct").hexdigest(),
    )
    target = tmp_path / spec.weights
    target.parent.mkdir()
    target.write_bytes(b"old")
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"bad"))
    ) as client:
        with pytest.raises(ValueError, match="checksum"):
            download(spec, tmp_path, client)
    assert target.read_bytes() == b"old" and list(target.parent.iterdir()) == [target]
    calls = []

    def get(request):
        calls.append(request)
        return httpx.Response(200, content=b"correct")

    with httpx.Client(transport=httpx.MockTransport(get)) as client:
        for _ in range(2):
            assert download(spec, tmp_path, client).read_bytes() == b"correct"
    assert len(calls) == 1


def test_single_lazy_load_under_concurrency(pipeline, detector):
    calls = []

    def load(*args):
        calls.append(1)
        return detector

    pipeline.registry.factories["yunet"] = load
    with ThreadPoolExecutor(4) as threads:
        list(threads.map(pipeline.registry.warmup, ["detector"] * 20))
    assert len(calls) == 1


def test_legacy_arcface_checks_its_own_weights(tmp_path, monkeypatch):
    from src.analysis.registry import DEFAULT_CONFIG, Catalog
    from utils import legacy

    catalog = Catalog.read(DEFAULT_CONFIG)
    monkeypatch.setattr(legacy, "DEFAULT_CONFIG", tmp_path / "registry.yaml")
    with pytest.raises(FileNotFoundError, match="arcface"):
        legacy.archive_args("arcface", catalog)
    path = tmp_path / catalog.models["arcface"].weights
    path.parent.mkdir(parents=True)
    path.write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match="arcface"):
        legacy.archive_args("arcface", catalog)
    catalog.models["arcface"] = catalog.models["arcface"].model_copy(
        update={"sha256": sha256(path.read_bytes()).hexdigest()}
    )
    assert str(path) in legacy.archive_args("arcface", catalog)


def test_detector_override_must_be_a_detector(monkeypatch):
    from src.analysis.registry import Registry

    monkeypatch.setenv("FACE_DETECTOR", "age")
    with pytest.raises(ValueError, match="invalid detector"):
        Registry.load()


def test_download_rejects_insecure_redirect(tmp_path):
    from utils.download import require_https

    spec = Spec(
        kind="age",
        weights="age.pth",
        url="https://test.invalid/model",
        sha256=sha256(b"model").hexdigest(),
    )

    def redirect(request):
        assert request.url.scheme == "https"
        return httpx.Response(302, headers={"location": "http://test.invalid/file"})

    with httpx.Client(
        transport=httpx.MockTransport(redirect),
        follow_redirects=True,
        event_hooks={"request": [require_https]},
    ) as client:
        with pytest.raises(ValueError, match="HTTPS"):
            download(spec, tmp_path, client)
    assert not list(tmp_path.iterdir())


def test_drive_temporary_html_response(tmp_path):
    spec = Spec(
        kind="age",
        weights="age.pth",
        url="https://drive.usercontent.google.com/download?id=test",
        sha256=sha256(b"model").hexdigest(),
    )
    replies = iter(
        [httpx.Response(200, html="confirmation"), httpx.Response(200, content=b"model")]
    )
    with httpx.Client(transport=httpx.MockTransport(lambda request: next(replies))) as client:
        assert download(spec, tmp_path, client).read_bytes() == b"model"
