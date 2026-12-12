import math
from dataclasses import dataclass


@dataclass
class TrackState:

    stable_side: int
    stable_point: tuple
    last_seen: int
    smoothed_point: tuple

    observations: int = 1

    initial_side: int = 0
    initial_frames: int = 0

    pending_side: int = 0
    pending_frames: int = 0

    crossing_valid: bool = False

    edge_entry: bool = False


class BidirectionalCounter:

    def __init__(
        self,
        line_start,
        line_end,
        entry_direction="negative_to_positive",
        tolerance=15,
        max_missing_frames=30,
        confirmation_frames=1,
        smoothing_alpha=1.0,
        min_track_age=1,
        initial_confirmation_frames=1,
        frame_width=None,
        edge_margin=0,
        edge_confirmation_frames=5,
        stability_margin=0
    ):

        self.line_start = line_start
        self.line_end = line_end

        self.entry_direction = entry_direction

        self.tolerance = tolerance
        self.max_missing_frames = max_missing_frames

        self.confirmation_frames = confirmation_frames
        self.smoothing_alpha = smoothing_alpha
        self.min_track_age = min_track_age

        self.initial_confirmation_frames = (
            initial_confirmation_frames
        )

        self.frame_width = frame_width
        self.edge_margin = edge_margin

        self.edge_confirmation_frames = (
            edge_confirmation_frames
        )

        self.stability_margin = stability_margin

        self.dx = line_end[0] - line_start[0]
        self.dy = line_end[1] - line_start[1]

        self.line_length = math.hypot(
            self.dx,
            self.dy
        )

        if self.line_length == 0:

            raise ValueError("Invalid counting line")

        if entry_direction not in (
            "negative_to_positive",
            "positive_to_negative"
        ):

            raise ValueError("Invalid entry direction")

        if (
            tolerance < 0
            or max_missing_frames < 1
            or confirmation_frames < 1
            or min_track_age < 1
            or initial_confirmation_frames < 1
            or edge_confirmation_frames < 1
            or edge_margin < 0
            or stability_margin < 0
            or not 0 < smoothing_alpha <= 1
        ):

            raise ValueError("Invalid counter settings")

        if frame_width is not None and frame_width <= 0:

            raise ValueError("Invalid frame width")

        self.reset()

    # ==========================================
    # RESET COUNTER
    # ==========================================

    def reset(self):

        self.in_count = 0
        self.out_count = 0

        self.track_states = {}
        self.events = []

    # ==========================================
    # CALCULATE DISTANCE FROM LINE
    # ==========================================

    def signed_distance(self, point):

        px, py = point
        ax, ay = self.line_start

        return (
            self.dx * (py - ay)
            - self.dy * (px - ax)
        ) / self.line_length

    # ==========================================
    # IDENTIFY THREE ZONES
    # ==========================================

    def get_side(self, point):

        distance = self.signed_distance(point)

        if distance > self.tolerance:

            return 1

        if distance < -self.tolerance:

            return -1

        return 0

    # ==========================================
    # IDENTIFY RELIABLE OUTER ZONES
    # ==========================================

    def get_stable_side(self, point):

        distance = self.signed_distance(point)

        threshold = (
            self.tolerance
            + self.stability_margin
        )

        if distance > threshold:

            return 1

        if distance < -threshold:

            return -1

        return 0

    # ==========================================
    # CHECK LEFT AND RIGHT FRAME EDGES
    # ==========================================

    def is_near_edge(self, point):

        if self.frame_width is None:

            return False

        if self.edge_margin == 0:

            return False

        x = point[0]

        return (
            x < self.edge_margin
            or x > (
                self.frame_width
                - 1
                - self.edge_margin
            )
        )

    # ==========================================
    # VALIDATE ACTUAL LINE INTERSECTION
    # ==========================================

    def crosses_boundary(
        self,
        previous,
        current
    ):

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
        ) / self.line_length ** 2

        return 0 <= projection <= 1

    # ==========================================
    # CLEAR PENDING CROSSING
    # ==========================================

    def clear_pending(self, state):

        state.pending_side = 0
        state.pending_frames = 0
        state.crossing_valid = False

    # ==========================================
    # UPDATE INDIVIDUAL PERSON
    # ==========================================

    def update(
        self,
        track_id,
        point,
        frame_index,
        timestamp=0.0
    ):

        state = self.track_states.get(track_id)

        # Remove expired tracking state
        if state is not None:

            if (
                frame_index - state.last_seen
                > self.max_missing_frames
            ):

                del self.track_states[track_id]

                state = None

        # ======================================
        # REGISTER NEW PERSON
        # ======================================

        if state is None:

            side = self.get_stable_side(point)

            edge_entry = self.is_near_edge(point)

            required_frames = (

                self.edge_confirmation_frames

                if edge_entry

                else self.initial_confirmation_frames
            )

            stable_side = (

                side

                if required_frames == 1

                else 0
            )

            self.track_states[track_id] = TrackState(

                stable_side=stable_side,

                stable_point=point,

                last_seen=frame_index,

                smoothed_point=point,

                initial_side=side,

                initial_frames=1 if side != 0 else 0,

                edge_entry=edge_entry
            )

            # Never count a newly appearing person
            return None

        # Prevent duplicate frame updates
        if frame_index <= state.last_seen:

            return None

        gap = frame_index - state.last_seen

        # Handle temporary detection loss
        if gap > 1:

            self.clear_pending(state)

            if state.stable_side == 0:

                state.initial_side = 0
                state.initial_frames = 0

        state.last_seen = frame_index

        state.observations += 1

        # ======================================
        # SMOOTH TRACKING POSITION
        # ======================================

        alpha = self.smoothing_alpha

        previous_x, previous_y = (
            state.smoothed_point
        )

        smoothed_point = (

            alpha * point[0]
            + (1 - alpha) * previous_x,

            alpha * point[1]
            + (1 - alpha) * previous_y
        )

        state.smoothed_point = smoothed_point

        raw_side = self.get_stable_side(point)

        smooth_side = self.get_stable_side(
            smoothed_point
        )

        # Both positions must agree
        side = (

            smooth_side

            if raw_side == smooth_side

            else 0
        )

        # ======================================
        # ESTABLISH RELIABLE STARTING SIDE
        # ======================================

        if state.stable_side == 0:

            # Person is inside neutral zone
            if side == 0:

                state.initial_side = 0
                state.initial_frames = 0

                return None

            # Confirm consecutive observations
            if state.initial_side == side:

                state.initial_frames += 1

            else:

                state.initial_side = side
                state.initial_frames = 1

            required_frames = (

                self.edge_confirmation_frames

                if state.edge_entry

                else self.initial_confirmation_frames
            )

            if (
                state.initial_frames
                >= required_frames
            ):

                state.stable_side = side

                state.stable_point = smoothed_point

            # Establishing a side is NOT a crossing
            return None

        # Wait for minimum track age
        if state.observations < self.min_track_age:

            self.clear_pending(state)

            return None

        # ======================================
        # NEUTRAL ZONE PROTECTION
        # ======================================

        if side == 0:

            self.clear_pending(state)

            return None

        # Person remains on original side
        if side == state.stable_side:

            state.stable_point = smoothed_point

            self.clear_pending(state)

            return None

        # ======================================
        # POTENTIAL COMPLETE CROSSING
        # ======================================

        if state.pending_side != side:

            state.pending_side = side

            state.pending_frames = 1

            state.crossing_valid = (
                self.crosses_boundary(
                    state.stable_point,
                    smoothed_point
                )
            )

        else:

            state.pending_frames += 1

        # Confirm opposite side
        if (
            state.pending_frames
            < self.confirmation_frames
        ):

            return None

        previous_side = state.stable_side

        valid = state.crossing_valid

        state.stable_side = side

        state.stable_point = smoothed_point

        self.clear_pending(state)

        # Reject crossing outside line segment
        if not valid:

            return None

        # ======================================
        # COUNT COMPLETED CROSSING
        # ======================================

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

        # Save crossing event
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

    # ==========================================
    # REMOVE EXPIRED TRACKS
    # ==========================================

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

    # ==========================================
    # RETURN FINAL COUNTS
    # ==========================================

    def get_counts(self):

        return {

            "in": self.in_count,

            "out": self.out_count,

            "total": self.in_count + self.out_count
        }