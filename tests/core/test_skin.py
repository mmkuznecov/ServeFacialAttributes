import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from skimage.color import rgb2lab

from src.analysis.face import Segmentation
from src.handlers.ita_handler.ita_calculator import calc_ita, extract_non_black
from src.handlers.skincolor_handler.skincolor_calculator import InsufficientSkin, SkinColorPredictor

model = SkinColorPredictor()


def test_fixture_determinism_and_response_size():
    root = Path("tests/test_images/skincolor_samples")
    rgb = np.asarray(Image.open(root / "00000.png"))
    mask = np.asarray(Image.open(root / "00000_mask.png"))
    a = model.predict(rgb, mask)
    b = model.predict(rgb, mask)
    assert a == b
    assert a["clusters"] == 5 and a["sampled_pixels"] == model.max_samples
    assert a["skin_pixels"] == np.sum(mask == 1)
    assert len(json.dumps(a, allow_nan=False)) < 512


def test_masked_background_and_flat_color():
    rgb = np.zeros((16, 16, 3), np.uint8)
    mask = np.zeros((16, 16), bool)
    mask[4:12, 4:12] = True
    rgb[mask] = [190, 130, 100]
    black = model.predict(rgb, mask)
    rgb[~mask] = 255
    white = model.predict(rgb, mask.astype(np.uint8) * 255)
    assert white == black
    expected = rgb2lab(np.uint8([[[190, 130, 100]]]))[0, 0]
    assert black["lum"] == pytest.approx(expected[0], abs=0.001)
    assert black["hue"] == pytest.approx(
        np.degrees(np.arctan2(expected[2], expected[1])), abs=0.001
    )
    assert black["clusters"] == 1


@pytest.mark.parametrize("count", [0, 1, 31, 64])
def test_empty_tiny_or_achromatic_region(count):
    image = np.full((8, 8, 3), 128, np.uint8)
    mask = (np.arange(64) < count).reshape(8, 8)
    with pytest.raises(InsufficientSkin):
        model.predict(image, mask)


@pytest.mark.parametrize("shape", [(8, 8, 3), (7, 8)])
def test_bad_masks(shape):
    with pytest.raises(ValueError, match="single-channel"):
        model.predict(np.zeros((8, 8, 3), np.uint8), np.zeros(shape))


def test_mask_schemas():
    labels = np.array([[0, 20, 30, 40, 50, 60, 70, 80, 1, 17]], np.uint8)
    image = np.zeros((1, 10, 3), np.uint8)
    assert np.flatnonzero(Segmentation(image, labels, "dlib81").skin()).tolist() == [1, 2, 3, 4, 5]
    assert np.flatnonzero(Segmentation(image, labels, "celebamask19").skin()).tolist() == [8]


def test_top_three_weighted_medians_and_circular_hue():
    lab = np.array(
        [[10, 10, 0], [20, 10, 0], [50, 10, 0.1], [60, 10, -0.1], [70, 10, 0], [70, 10, 0]]
    )
    result = model.get_scalar_values(lab, np.array([1, 3, 5, 7, 9, 9]))
    assert result["lum"] == pytest.approx(62.5)
    assert min(result["hue"], 360 - result["hue"]) < 0.01
    assert result["hue_std"] < 1


def test_ita_no_unsigned_underflow_or_overflow():
    rgb = np.uint8([[[0, 0, 0], [128, 128, 0], [0, 0, 255]]])
    assert extract_non_black(rgb).shape == (1, 2, 3)
    assert 8 < calc_ita(rgb[:, 2:]) < 11
    with pytest.raises(ValueError):
        calc_ita(rgb[:, :1])


def test_reencoding_stability_on_sample():
    root = Path("tests/test_images/skincolor_samples")
    original = Image.open(root / "00000.png")
    mask = np.asarray(Image.open(root / "00000_mask.png"))
    ref = model.predict(np.asarray(original), mask)
    for quality in (95, 90, 80, 70):
        encoded = BytesIO()
        original.save(encoded, format="JPEG", quality=quality)
        output = model.predict(np.asarray(Image.open(encoded)), mask)
        assert abs(output["lum"] - ref["lum"]) < 2
        assert abs(output["hue"] - ref["hue"]) < 3
