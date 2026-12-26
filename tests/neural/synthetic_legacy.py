"""Run legacy shape/format tests with random parameters in an isolated working directory."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torchvision

from src.analysis.registry import DEFAULT_CONFIG, Catalog
from tests.neural.test_adapters import checkpoint


def main():
    project = DEFAULT_CONFIG.parent.parent
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tests").mkdir()
        (root / "tests/test_images").symlink_to(
            project / "tests/test_images", target_is_directory=True
        )
        for spec in Catalog.read(DEFAULT_CONFIG).models.values():
            if spec.kind not in ("classifier", "deeplab"):
                continue
            path = root / "models" / spec.weights
            path.parent.mkdir(parents=True, exist_ok=True)
            if spec.kind == "classifier":
                labels = DEFAULT_CONFIG.parent / spec.weights.parent.parent / "index_to_name.json"
                (path.parent.parent / labels.name).symlink_to(labels)
                n = len(json.loads(labels.read_text()))
                shared = root / f"resnet50-{n}.pth"
                if not shared.exists():
                    model = torchvision.models.resnet50(weights=None, num_classes=n if n > 2 else 1)
                    torch.save(model.state_dict(), shared)
                path.symlink_to(shared)
            else:
                torch.save(checkpoint("deeplab"), path)
        tests = project / "tests/handler_tests"
        files = sorted(tests.glob("classifier*_test.py")) + sorted(tests.glob("deeplab*_test.py"))
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *files],
            cwd=root,
            env=dict(os.environ, PYTHONPATH=str(project)),
            check=True,
        )


if __name__ == "__main__":
    main()
