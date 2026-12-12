import torch
from ultralytics import YOLO


class PersonDetector:

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.25,
        image_size=640
    ):
        self.device = (
            0 if torch.cuda.is_available()
            else "cpu"
        )

        self.confidence = confidence
        self.image_size = image_size
        self.model = YOLO(model_path)

    def detect(self, frame):

        return self.model.predict(
            source=frame,
            classes=[0],
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False
        )[0]

    def get_device(self):

        if self.device == "cpu":
            return "CPU"

        return torch.cuda.get_device_name(0)