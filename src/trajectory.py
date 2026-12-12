import math

from collections import deque
from dataclasses import dataclass, field
from statistics import median


@dataclass
class TrajectoryState:

    points: deque = field(default_factory=deque)

    last_seen: int = 0

    last_point: tuple = None

    rejected_frames: int = 0


class TrajectoryStabilizer:

    def __init__(
        self,
        history_size=5,
        max_jump=45,
        max_missing_frames=60,
        recovery_frames=3
    ):

        if (
            history_size < 1
            or max_jump <= 0
            or max_missing_frames < 1
            or recovery_frames < 1
        ):
            raise ValueError("Invalid trajectory settings")

        self.history_size = history_size
        self.max_jump = max_jump

        self.max_missing_frames = max_missing_frames
        self.recovery_frames = recovery_frames

        self.states = {}
        self.rejected_count = 0

    def update(
        self,
        track_id,
        point,
        frame_index
    ):

        state = self.states.get(track_id)

        if (
            state is not None
            and frame_index - state.last_seen
            > self.max_missing_frames
        ):

            del self.states[track_id]
            state = None

        # Register new tracking ID
        if state is None:

            state = TrajectoryState(

                points=deque(
                    [point],
                    maxlen=self.history_size
                ),

                last_seen=frame_index,

                last_point=point
            )

            self.states[track_id] = state

            return point

        # Prevent duplicate frame updates
        if frame_index <= state.last_seen:

            return None

        gap = frame_index - state.last_seen

        state.last_seen = frame_index

        # Calculate movement distance
        distance = math.hypot(

            point[0] - state.last_point[0],

            point[1] - state.last_point[1]
        )

        allowed_jump = self.max_jump * min(gap, 3)

        # Reject unrealistic position jumps
        if distance > allowed_jump:

            state.rejected_frames += 1

            self.rejected_count += 1

            # Reinitialize after repeated rejection
            if (
                state.rejected_frames
                >= self.recovery_frames
            ):

                state.points.clear()

                state.points.append(point)

                state.last_point = point

                state.rejected_frames = 0

            # Do not send rejected positions
            # to the counting engine
            return None

        state.rejected_frames = 0

        state.last_point = point

        state.points.append(point)

        # Median filtering removes isolated noise
        filtered_x = median(
            p[0] for p in state.points
        )

        filtered_y = median(
            p[1] for p in state.points
        )

        return (
            float(filtered_x),
            float(filtered_y)
        )

    def cleanup(self, frame_index):

        expired = [

            track_id

            for track_id, state
            in self.states.items()

            if frame_index - state.last_seen
            > self.max_missing_frames
        ]

        for track_id in expired:

            del self.states[track_id]

    def reset(self):

        self.states.clear()

        self.rejected_count = 0