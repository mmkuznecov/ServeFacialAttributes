"""Optional TorchServe packaging for old consumers, driven by the same catalog."""

import argparse
import os
import subprocess
import sysconfig
from pathlib import Path

from src.analysis.registry import DEFAULT_CONFIG, Catalog, verify

HANDLERS = {
    "classifier": "classifiers_handler/classifier_handler.py",
    "yolo": "face_detection_handler/face_detection_handler.py",
    "age": "mivolo_handler/mivolo_handler.py",
    "ita": "ita_handler/ita_handler.py",
    "skin": "skincolor_handler/skincolor_handler.py",
    "dlib": "dlib_segmentator_handler/dlib_segmentator_handler.py",
    "deeplab": "deeplab_segmentator_handler/deeplab_segmentator_handler.py",
    "arcface": "arcface_handler/arcface_handler.py",
    "headpose": "headpose_handler/headposehandler.py",
}
STORE = Path("deployment/model_store")
SCRIPTS = Path(sysconfig.get_path("scripts"))


def archive_args(name, catalog):
    spec = catalog.models[name]
    handler = Path("src/handlers") / HANDLERS[spec.kind]
    files = [
        p
        for p in sorted(handler.parent.glob("*.py"))
        if p not in (handler, handler.parent / "__init__.py")
    ]
    args = [
        str(SCRIPTS / "torch-model-archiver"),
        "--model-name",
        name,
        "--version",
        "1.0",
        "--handler",
        str(handler),
        "--export-path",
        str(STORE),
        "--force",
    ]
    artifact = catalog.models[spec.requires[0]] if spec.kind == "ita" else spec
    if artifact.weights:
        weights = DEFAULT_CONFIG.parent / artifact.weights
        if not verify(weights, artifact.sha256):
            raise FileNotFoundError(weights)
        args.extend(["--serialized-file", str(weights)])
        if spec.kind == "classifier":
            files.append(weights.parent.parent / "index_to_name.json")
    if files:
        args.extend(["--extra-files", ",".join(map(str, files))])
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "serve"])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    catalog = Catalog.read(DEFAULT_CONFIG)
    supported = [
        name
        for name, spec in catalog.models.items()
        if spec.kind in HANDLERS and name != "apparent_skincolor_deeplab"
    ]
    names = args.names or supported
    if set(names) - set(supported):
        parser.error("unsupported legacy model")
    if args.action == "build":
        STORE.mkdir(parents=True, exist_ok=True)
        commands = [archive_args(name, catalog) for name in names]
        for command in commands:
            subprocess.run(command, check=True)
    else:
        for name in names:
            if not (STORE / f"{name}.mar").is_file():
                parser.error(f"missing archive for {name}")
        os.environ["TS_IS_RUNNING"] = "true"
        os.execv(
            str(SCRIPTS / "torchserve"),
            [
                "torchserve",
                "--start",
                "--foreground",
                "--model-store",
                str(STORE),
                "--ts-config",
                "deployment/config.properties",
                "--models",
                *[f"{name}={name}.mar" for name in names],
            ],
        )


if __name__ == "__main__":
    main()
