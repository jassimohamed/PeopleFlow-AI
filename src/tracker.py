from pathlib import Path
from src.detector import PersonDetector


class PersonTracker(PersonDetector):

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.25,
        image_size=640
    ):

        super().__init__(
            model_path=model_path,
            confidence=confidence,
            image_size=image_size
        )

        self.tracker_config = str(
            Path(__file__).resolve().parent.parent
            / "configs"
            / "botsort_custom.yaml"
        )

    def track(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            classes=[0],
            conf=self.confidence,
            iou=0.65,
            imgsz=self.image_size,
            tracker=self.tracker_config,
            device=self.device,
            verbose=False
        )[0]

        people = []

        if results.boxes is None:
            return people

        if results.boxes.id is None:
            return people

        boxes = results.boxes.xyxy.cpu().numpy()
        ids = results.boxes.id.int().cpu().tolist()
        scores = results.boxes.conf.cpu().tolist()

        for box, track_id, score in zip(
            boxes, ids, scores
        ):

            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            people.append({
                "track_id": track_id,
                "bbox": (x1, y1, x2, y2),
                "confidence": float(score),
                "center": (center_x, center_y),
                "foot_point": (center_x, y2)
            })

        return people