import math
from dataclasses import dataclass


@dataclass
class IdentityState:
    identity: int
    raw_id: int
    point: tuple
    last_seen: int
    velocity: tuple = (0.0, 0.0)
    observations: int = 1


class IdentityManager:

    def __init__(
        self,
        max_gap=8,
        max_distance=30,
        ambiguity_margin=12,
        min_observations=4
    ):
        self.max_gap = max_gap
        self.max_distance = max_distance
        self.ambiguity_margin = ambiguity_margin
        self.min_observations = min_observations

        self.reset()

    def reset(self):
        self.states = {}
        self.raw_to_identity = {}
        self.next_identity = 1
        self.recovered_count = 0

    def distance(self, a, b):
        return math.hypot(
            a[0] - b[0],
            a[1] - b[1]
        )

    def predict(self, state, frame_index):
        gap = frame_index - state.last_seen

        return (
            state.point[0] + state.velocity[0] * gap,
            state.point[1] + state.velocity[1] * gap
        )

    def register(self, raw_id, point, frame_index):
        identity = self.next_identity
        self.next_identity += 1

        self.states[identity] = IdentityState(
            identity=identity,
            raw_id=raw_id,
            point=point,
            last_seen=frame_index
        )

        self.raw_to_identity[raw_id] = identity

        return identity

    def update_state(
        self,
        identity,
        raw_id,
        point,
        frame_index
    ):
        state = self.states[identity]

        gap = frame_index - state.last_seen

        if gap > 0:
            vx = (point[0] - state.point[0]) / gap
            vy = (point[1] - state.point[1]) / gap

            state.velocity = (
                0.5 * state.velocity[0] + 0.5 * vx,
                0.5 * state.velocity[1] + 0.5 * vy
            )

            state.observations += 1

        state.raw_id = raw_id
        state.point = point
        state.last_seen = frame_index

        self.raw_to_identity[raw_id] = identity

    def cleanup(self, frame_index):
        expired = [
            identity
            for identity, state in self.states.items()
            if frame_index - state.last_seen > self.max_gap
        ]

        for identity in expired:
            state = self.states.pop(identity)

            if self.raw_to_identity.get(
                state.raw_id
            ) == identity:
                self.raw_to_identity.pop(
                    state.raw_id,
                    None
                )

    def update(self, people, frame_index):
        self.cleanup(frame_index)

        active_raw_ids = {
            person["track_id"]
            for person in people
        }

        assigned = {}
        occupied = set()
        unmatched = []

        # Preserve existing identities first
        for person in people:
            raw_id = person["track_id"]

            point = person["foot_point"]

            identity = self.raw_to_identity.get(raw_id)

            if (
                identity in self.states
                and identity not in occupied
            ):
                self.update_state(
                    identity,
                    raw_id,
                    point,
                    frame_index
                )

                assigned[raw_id] = identity
                occupied.add(identity)

            else:
                unmatched.append(person)

        # Find possible identity recovery matches
        candidates = []

        for person in unmatched:
            raw_id = person["track_id"]
            point = person["foot_point"]

            for identity, state in self.states.items():

                if identity in occupied:
                    continue

                if state.raw_id in active_raw_ids:
                    continue

                if state.observations < self.min_observations:
                    continue

                gap = frame_index - state.last_seen

                if not 1 <= gap <= self.max_gap:
                    continue

                predicted = self.predict(
                    state,
                    frame_index
                )

                distance = self.distance(
                    point,
                    predicted
                )

                if distance <= self.max_distance:
                    candidates.append(
                        (distance, raw_id, identity)
                    )

        candidates.sort()

        # Reject ambiguous matches
        for distance, raw_id, identity in candidates:

            if raw_id in assigned:
                continue

            if identity in occupied:
                continue

            ambiguous = any(
                (
                    other_raw == raw_id
                    and other_identity != identity
                    or other_identity == identity
                    and other_raw != raw_id
                )
                and abs(other_distance - distance)
                < self.ambiguity_margin

                for other_distance, other_raw, other_identity
                in candidates
            )

            if ambiguous:
                continue

            person = next(
                p for p in unmatched
                if p["track_id"] == raw_id
            )

            old_raw_id = self.states[identity].raw_id

            self.raw_to_identity.pop(
                old_raw_id,
                None
            )

            self.update_state(
                identity,
                raw_id,
                person["foot_point"],
                frame_index
            )

            assigned[raw_id] = identity
            occupied.add(identity)

            self.recovered_count += 1

        # Register genuinely new identities
        for person in unmatched:
            raw_id = person["track_id"]

            if raw_id not in assigned:
                assigned[raw_id] = self.register(
                    raw_id,
                    person["foot_point"],
                    frame_index
                )

        # Return people with persistent identities
        results = []

        for person in people:
            result = person.copy()

            raw_id = person["track_id"]

            result["raw_track_id"] = raw_id
            result["track_id"] = assigned[raw_id]

            results.append(result)

        return results