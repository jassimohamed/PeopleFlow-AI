
import math
from dataclasses import dataclass


@dataclass
class TrackState:
    stable_side: int
    stable_point: tuple
    last_seen: int


class BidirectionalCounter:

    def __init__(
        self,
        line_start,
        line_end,
        entry_direction="negative_to_positive",
        tolerance=15,
        max_missing_frames=30
    ):
        self.line_start = line_start
        self.line_end = line_end
        self.entry_direction = entry_direction
        self.tolerance = tolerance
        self.max_missing_frames = max_missing_frames

        self.dx = line_end[0] - line_start[0]
        self.dy = line_end[1] - line_start[1]
        self.line_length = math.hypot(self.dx, self.dy)

        if self.line_length == 0:
            raise ValueError("Counting line cannot have zero length")

        if entry_direction not in (
            "negative_to_positive",
            "positive_to_negative"
        ):
            raise ValueError("Invalid entry direction")

        if tolerance < 0 or max_missing_frames < 1:
            raise ValueError("Invalid counter configuration")

        self.reset()

    def reset(self):
        self.in_count = 0
        self.out_count = 0
        self.track_states = {}
        self.events = []

    def signed_distance(self, point):
        px, py = point
        ax, ay = self.line_start

        return (
            self.dx * (py - ay)
            - self.dy * (px - ax)
        ) / self.line_length

    def get_side(self, point):
        distance = self.signed_distance(point)

        if distance > self.tolerance:
            return 1

        if distance < -self.tolerance:
            return -1

        return 0

    def crosses_boundary(self, previous, current):
        d1 = self.signed_distance(previous)
        d2 = self.signed_distance(current)

        if d1 * d2 >= 0:
            return False

        ratio = d1 / (d1 - d2)

        ix = previous[0] + ratio * (
            current[0] - previous[0]
        )
        iy = previous[1] + ratio * (
            current[1] - previous[1]
        )

        ax, ay = self.line_start

        projection = (
            (ix - ax) * self.dx
            + (iy - ay) * self.dy
        ) / (self.line_length ** 2)

        return 0 <= projection <= 1

    def update(
        self,
        track_id,
        point,
        frame_index,
        timestamp=0.0
    ):
        side = self.get_side(point)
        state = self.track_states.get(track_id)

        if (
            state is not None
            and frame_index - state.last_seen
            > self.max_missing_frames
        ):
            del self.track_states[track_id]
            state = None

        # New person: establish an initial stable side.
        if state is None:
            if side != 0:
                self.track_states[track_id] = TrackState(
                    stable_side=side,
                    stable_point=point,
                    last_seen=frame_index
                )
            return None

        state.last_seen = frame_index

        # Ignore movement inside the tolerance zone.
        if side == 0:
            return None

        # Person remains on the same side.
        if side == state.stable_side:
            state.stable_point = point
            return None

        # Person has reached the opposite stable side.
        previous_side = state.stable_side
        previous_point = state.stable_point

        state.stable_side = side
        state.stable_point = point

        # Reject crossings outside the finite line.
        if not self.crosses_boundary(
            previous_point, point
        ):
            return None

        movement = (
            "negative_to_positive"
            if previous_side == -1 and side == 1
            else "positive_to_negative"
        )

        if movement == self.entry_direction:
            direction = "IN"
            self.in_count += 1
        else:
            direction = "OUT"
            self.out_count += 1

        event = {
            "track_id": track_id,
            "direction": direction,
            "frame": frame_index,
            "timestamp": round(timestamp, 3),
            "in_count": self.in_count,
            "out_count": self.out_count
        }

        self.events.append(event)

        return event

    def cleanup(self, frame_index):
        expired = [
            track_id
            for track_id, state
            in self.track_states.items()
            if frame_index - state.last_seen
            > self.max_missing_frames
        ]

        for track_id in expired:
            del self.track_states[track_id]

    def get_counts(self):
        return {
            "in": self.in_count,
            "out": self.out_count,
            "total": self.in_count + self.out_count
        }
