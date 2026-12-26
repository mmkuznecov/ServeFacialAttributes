import dlib
import numpy as np
import cv2

CHIN = [6, 7, 8, 9, 10]
RIGHT_CHEEK = [1, 2, 3, 4, 31]
LEFT_CHEEK = [15, 14, 13, 12, 35]
NOSE = [31, 32, 33, 34, 35, 27]
LEFT_EYE = [42, 43, 44, 45, 46, 47]
RIGHT_EYE = [36, 37, 38, 39, 40, 41]
FOREHEAD = [
    0,
    77,
    75,
    76,
    68,
    69,
    70,
    71,
    80,
    72,
    73,
    79,
    74,
    78,
    16,
    26,
    25,
    24,
    23,
    22,
    27,
    21,
    20,
    19,
    18,
    17,
]

SEGMENTATION_COLOR_MAPPING = {
    tuple(NOSE): 60,
    tuple(LEFT_EYE): 70,
    tuple(RIGHT_EYE): 80,
    tuple(FOREHEAD): 50,
    tuple(LEFT_CHEEK): 40,
    tuple(RIGHT_CHEEK): 30,
    tuple(CHIN): 20,
}


class DlibSegmentator:
    def __init__(self, predictor_path: str) -> None:
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

    def segment_face(self, image: np.ndarray, box=None) -> np.ndarray:
        """RGB input. If the caller already has a detection, never re-detect."""
        faces = self.detector(image) if box is None else [dlib.rectangle(*box)]
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for face in faces:
            points = np.array(
                [(p.x, p.y) for p in self.predictor(image, face).parts()], dtype=np.int32
            )
            for indices, label in SEGMENTATION_COLOR_MAPPING.items():
                cv2.fillPoly(mask, [points[list(indices)]], label)
        return mask
