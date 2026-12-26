from ts.torch_handler.base_handler import BaseHandler
from PIL import Image
import base64
import io
import numpy as np
import os
from typing import List, Dict, Any

TS_IS_RUNNING = bool(os.environ.get("TS_IS_RUNNING"))

if TS_IS_RUNNING:
    from skincolor_calculator import SkinColorPredictor
else:
    from .skincolor_calculator import SkinColorPredictor


class SkinColorHandler(BaseHandler):
    """Handler for predicting skin color values."""

    def initialize(self, context: Any) -> None:
        self.manifest = context.manifest
        properties = context.system_properties
        self.skin_color_predictor = SkinColorPredictor()

    def preprocess(self, data: List[Dict[str, Any]]) -> List[Dict[str, np.ndarray]]:
        input_data = []
        for request_data in data:
            # Extract image and mask data from the request body
            body = request_data.get("body")
            if body is None:
                raise ValueError("Request body is missing")

            image_base64 = body.get("image")
            mask_base64 = body.get("mask")

            if image_base64 is None or mask_base64 is None:
                raise ValueError("Both 'image' and 'mask' must be provided in the request body.")

            # Decode base64 strings to bytes
            image_bytes = base64.b64decode(image_base64)
            mask_bytes = base64.b64decode(mask_base64)

            image = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
            mask = np.asarray(Image.open(io.BytesIO(mask_bytes)))
            if body.get("mask_schema") == "dlib81":
                mask = np.isin(mask, (20, 30, 40, 50, 60))
            input_data.append(
                {
                    "image": image,
                    "mask": mask,
                    "return_raw_values": body.get("return_raw_values") is True,
                }
            )
        return input_data

    def inference(self, input_data):
        return [self.skin_color_predictor.predict(**data) for data in input_data]

    def postprocess(self, inference_output):
        return [
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in result.items()
            }
            for result in inference_output
        ]
