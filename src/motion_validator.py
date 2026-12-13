from dataclasses import dataclass


@dataclass
class MotionResult:
    valid: bool
    displacement: float
    consistency: float
    reason: str


class MotionValidator:

    def __init__(
        self,
        min_displacement=30,
        min_consistency=0.65,
        min_observations=5
    ):
        self.min_displacement = min_displacement
        self.min_consistency = min_consistency
        self.min_observations = min_observations

    def validate(self, distances, direction_sign):

        if direction_sign not in (-1, 1):
            raise ValueError("Invalid direction sign")

        if len(distances) < self.min_observations:
            return MotionResult(
                False, 0, 0, "Insufficient observations"
            )

        displacement = (
            distances[-1] - distances[0]
        ) * direction_sign

        movements = [
            (current - previous) * direction_sign
            for previous, current in zip(
                distances[:-1], distances[1:]
            )
        ]

        forward = sum(max(0, value) for value in movements)
        backward = sum(max(0, -value) for value in movements)

        total_movement = forward + backward

        consistency = (
            forward / total_movement
            if total_movement > 0
            else 0
        )

        if displacement < self.min_displacement:
            return MotionResult(
                False,
                displacement,
                consistency,
                "Insufficient displacement"
            )

        if consistency < self.min_consistency:
            return MotionResult(
                False,
                displacement,
                consistency,
                "Inconsistent movement"
            )

        return MotionResult(
            True,
            displacement,
            consistency,
            "Valid movement"
        )