from ts.torch_handler.base_handler import BaseHandler
from ultralytics import YOLO
from PIL import Image
import io
from typing import List, Dict, Any


class YOLOv8FaceDetectionHandler(BaseHandler):
    """
    TorchServe handler for YOLOv8 face detection.
    """

    def initialize(self, context: Any) -> None:
        """Initialize method loads the model."""
        self.manifest = context.manifest
        properties = context.system_properties
        model_dir = properties.get("model_dir")
        serialized_file = self.manifest["model"]["serializedFile"]
        model_pt_path = f"{model_dir}/{serialized_file}"
        self.model = YOLO(model_pt_path)

    def preprocess(self, data: List[Dict[str, Any]]) -> List[Image.Image]:
        """Preprocess the input data."""
        images = []

        for row in data:
            image = row.get("data") or row.get("body")
            image = Image.open(io.BytesIO(image)).convert("RGB")
            images.append(image)

        return images

    def inference(self, imgs: List[Image.Image]) -> List[Any]:
        """Run inference on the preprocessed data."""
        return self.model(imgs, verbose=False)

    def postprocess(self, inference_output: List[Any]) -> List[Dict[str, Any]]:
        # Preserve the legacy center-xywh field for existing consumers.
        return [
            {
                "boxes": r.boxes.xywh.cpu().tolist(),
                "xyxy": r.boxes.xyxy.cpu().tolist(),
                "scores": r.boxes.conf.cpu().tolist(),
            }
            for r in inference_output
        ]
