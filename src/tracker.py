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

        result = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=[0],
            conf=self.confidence,
            iou=0.65,
            imgsz=self.image_size,
            device=self.device,
            verbose=False
        )[0]

        tracks = []

        if result.boxes is None:
            return tracks

        if result.boxes.id is None:
            return tracks

        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()

        for box, track_id, score in zip(
            boxes, ids, scores
        ):

            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            tracks.append({
                "track_id": track_id,

                "bbox": (x1, y1, x2, y2),

                "confidence": float(score),

                "center": (center_x, center_y),

                "foot_point": (center_x, y2)
            })

        return tracks