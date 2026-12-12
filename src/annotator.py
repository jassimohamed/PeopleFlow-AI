
import cv2
import numpy as np

from collections import defaultdict, deque


class VideoAnnotator:

    def __init__(self, trail_length=25):

        self.trails = defaultdict(
            lambda: deque(maxlen=trail_length)
        )

    def draw_boundary(self, frame, counter):

        a = np.array(
            counter.line_start,
            dtype=float
        )

        b = np.array(
            counter.line_end,
            dtype=float
        )

        normal = np.array([
            -counter.dy,
            counter.dx
        ]) / counter.line_length

        offset = normal * counter.tolerance

        # Create tolerance zone
        polygon = np.array([
            a + offset,
            b + offset,
            b - offset,
            a - offset
        ], dtype=np.int32)

        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            [polygon],
            (0, 200, 255)
        )

        cv2.addWeighted(
            overlay,
            0.18,
            frame,
            0.82,
            0,
            frame
        )

        # Draw main counting boundary
        cv2.line(
            frame,
            tuple(a.astype(int)),
            tuple(b.astype(int)),
            (0, 220, 255),
            2,
            cv2.LINE_AA
        )

        # Draw tolerance zone edges
        cv2.line(
            frame,
            tuple((a + offset).astype(int)),
            tuple((b + offset).astype(int)),
            (0, 160, 255),
            1,
            cv2.LINE_AA
        )

        cv2.line(
            frame,
            tuple((a - offset).astype(int)),
            tuple((b - offset).astype(int)),
            (0, 160, 255),
            1,
            cv2.LINE_AA
        )

        midpoint = (a + b) / 2

        # Determine entry direction
        if counter.entry_direction == "positive_to_negative":
            normal = -normal

        arrow_start = midpoint - normal * 35
        arrow_end = midpoint + normal * 35

        # Draw entry direction arrow
        cv2.arrowedLine(
            frame,
            tuple(arrow_start.astype(int)),
            tuple(arrow_end.astype(int)),
            (80, 255, 100),
            3,
            tipLength=0.25
        )

        cv2.putText(
            frame,
            "IN",
            tuple((arrow_end + 8).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 255, 100),
            2
        )

    def draw_tracks(self, frame, tracks):

        for person in tracks:

            track_id = person["track_id"]

            x1, y1, x2, y2 = person["bbox"]

            # Actual smoothed counting point
            point = person.get(
                "counting_point",
                person["foot_point"]
            )

            confidence = person["confidence"]

            # Generate individual tracking color
            color = (
                80 + (track_id * 37) % 175,
                80 + (track_id * 67) % 175,
                80 + (track_id * 97) % 175
            )

            # Update movement history
            self.trails[track_id].append(point)

            # Draw movement trail
            if len(self.trails[track_id]) > 1:

                points = np.array(
                    self.trails[track_id],
                    dtype=np.int32
                )

                cv2.polylines(
                    frame,
                    [points],
                    False,
                    color,
                    2,
                    cv2.LINE_AA
                )

            # Draw person bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Create tracking label
            label = f"ID {track_id} | {confidence:.0%}"

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                1
            )

            label_y = max(th + 8, y1)

            # Draw label background
            cv2.rectangle(
                frame,
                (x1, label_y - th - 8),
                (x1 + tw + 8, label_y),
                color,
                -1
            )

            # Draw tracking label
            cv2.putText(
                frame,
                label,
                (x1 + 4, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (15, 15, 15),
                1,
                cv2.LINE_AA
            )

            # Draw actual counting point
            cv2.circle(
                frame,
                point,
                5,
                (0, 255, 255),
                -1
            )

    def draw_dashboard(
        self,
        frame,
        counter,
        active_people
    ):

        overlay = frame.copy()

        # Dashboard background
        cv2.rectangle(
            overlay,
            (10, 10),
            (310, 115),
            (15, 20, 30),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.85,
            frame,
            0.15,
            0,
            frame
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Application name
        cv2.putText(
            frame,
            "PEOPLEFLOW AI",
            (22, 34),
            font,
            0.6,
            (255, 255, 255),
            2
        )

        # IN count
        cv2.putText(
            frame,
            f"IN: {counter.in_count}",
            (22, 67),
            font,
            0.8,
            (80, 255, 100),
            2
        )

        # OUT count
        cv2.putText(
            frame,
            f"OUT: {counter.out_count}",
            (155, 67),
            font,
            0.8,
            (255, 180, 70),
            2
        )

        # Active tracked people
        cv2.putText(
            frame,
            f"Active tracks: {active_people}",
            (22, 98),
            font,
            0.5,
            (210, 210, 210),
            1
        )

    def annotate(self, frame, tracks, counter):

        self.draw_boundary(
            frame,
            counter
        )

        self.draw_tracks(
            frame,
            tracks
        )

        self.draw_dashboard(
            frame,
            counter,
            len(tracks)
        )

        return frame
