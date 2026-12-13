from pathlib import Path

from src.detector import PersonDetector


class PersonTracker(PersonDetector):

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.10,
        image_size=960
    ):

        super().__init__(
            model_path=model_path,
            confidence=confidence,
            image_size=image_size
        )

        self.tracker_config = (
            Path(__file__).resolve().parent.parent
            / "configs"
            / "botsort_custom.yaml"
        )

    def track(self, frame):

        results = self.model.track(

            source=frame,

            persist=True,

            tracker=str(self.tracker_config),

            classes=[0],

            conf=self.confidence,

            iou=0.65,

            imgsz=self.image_size,

            device=self.device,

            verbose=False

        )

        people = []

        if not results:
            return people

        result = results[0]

        boxes = result.boxes

        if boxes is None or boxes.id is None:
            return people

        coordinates = boxes.xyxy.cpu().numpy()

        track_ids = boxes.id.int().cpu().tolist()

        confidences = boxes.conf.cpu().tolist()

        for bbox, track_id, confidence in zip(
            coordinates,
            track_ids,
            confidences
        ):

            x1, y1, x2, y2 = map(int, bbox)

            center_x = (x1 + x2) // 2

            center_y = (y1 + y2) // 2

            people.append({

                "track_id": int(track_id),

                "bbox": (x1, y1, x2, y2),

                "confidence": float(confidence),

                "center": (
                    center_x,
                    center_y
                ),

                "foot_point": (
                    center_x,
                    y2
                )

            })

        return people

