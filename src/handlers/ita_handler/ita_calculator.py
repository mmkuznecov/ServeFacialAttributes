from typing import Optional
import cv2
import numpy as np


def extract_non_black(img: np.ndarray) -> np.ndarray:
    return img[np.any(img != 0, axis=-1)].reshape(1, -1, 3)


def calc_ita(masked_img: np.ndarray) -> float:
    """Pixel ITA in degrees, using physical (signed) CIELAB coordinates."""
    if not masked_img.size:
        raise ValueError("empty skin region")
    lab = cv2.cvtColor(masked_img.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lightness, b = lab[..., 0], lab[..., 2]
    valid = np.abs(b) > 1e-6
    if not valid.any():
        raise ValueError("undefined ITA")
    angles = np.degrees(np.arctan((lightness[valid] - 50) / b[valid]))
    return round(float(np.median(angles)), 2)


class ITACalculator:
    def __init__(self, predictor_path: str):
        import dlib

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

    def calculate_ita(self, image: np.ndarray) -> Optional[float]:
        for face in self.detector(image):
            landmarks = self.predictor(image, face)
            points = np.array(
                [(landmarks.part(i).x, landmarks.part(i).y) for i in [31, 32, 33, 34, 35, 27]],
                dtype=np.int32,
            )
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [points], 1)
            try:
                return calc_ita(image[mask == 1].reshape(1, -1, 3))
            except ValueError:
                return None
        return None
