"""Architecture/serialization checks only. No trained parameters are required."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image

from src.analysis.adapters import FACTORIES
from src.analysis.face import Face, Segmentation
from src.analysis.registry import Spec


def checkpoint(kind):
    if kind == "classifier":
        return torchvision.models.resnet50(weights=None, num_classes=1).state_dict()
    if kind == "arcface":
        from src.handlers.arcface_handler.arcface_resnet import resnet_face18

        return resnet_face18(False).state_dict()
    if kind == "headpose":
        from src.handlers.headpose_handler.sixdrepnet360 import SixDRepNet360

        return SixDRepNet360(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3]).state_dict()
    if kind == "age":
        from src.handlers.mivolo_handler.mi_volo import create_model

        model = create_model("mivolo_d1_224", num_classes=1)
        return dict(
            state_dict=model.state_dict(), min_age=0, max_age=100, avg_age=50, no_gender=True
        )
    if kind == "deeplab":
        import segmentation_models_pytorch as smp

        return smp.DeepLabV3Plus(
            encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=19
        ).state_dict()
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["age", "arcface", "headpose", "classifier", "deeplab"])
def test_roundtrip(kind, tmp_path):
    torch.manual_seed(42)
    weights = tmp_path / "weights/test.pth"
    weights.parent.mkdir()
    (tmp_path / "index_to_name.json").write_text(json.dumps({"0": "off", "1": "on"}))
    torch.save(checkpoint(kind), weights)
    model = FACTORIES[kind](Spec(kind=kind), weights)
    image = Image.open(Path("tests/test_images/bald.jpg")).convert("RGB")
    faces = [Face(i, (195, 45, 327, 226), 1, (), image) for i in range(2)]
    results = list(model.predict_batch(faces))
    assert len(results) == 2
    for output in results:
        if kind == "deeplab":
            assert isinstance(output, Segmentation)
            assert output.labels.shape == (181, 132)
            assert output.labels.max() < 19
        elif kind == "arcface":
            assert len(output) == 512 and np.isfinite(output).all()
        else:
            expected = {
                "age": {"age"},
                "headpose": {"pitch", "yaw", "roll"},
                "classifier": {"on", "off"},
            }
            assert set(output) == expected[kind]
            assert np.isfinite(list(output.values())).all()
