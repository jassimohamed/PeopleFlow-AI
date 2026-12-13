import csv
import json
import time

from pathlib import Path
from itertools import product

from src.counter import BidirectionalCounter
from src.trajectory import TrajectoryStabilizer
from replay_trajectories import load_trajectories


TRAJECTORY_PATH = Path(
    "outputs/test2_exp3_annotated_trajectory.csv"
)

EVENTS_PATH = Path(
    "outputs/test2_exp3_events.csv"
)

OUTPUT_PATH = Path(
    "outputs/test2_gap_experiments.csv"
)

VIDEO_FPS = 29.97002997002997
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720

LINE_START = (0, 575)
LINE_END = (1279, 575)

MAX_JUMP = max(
    20,
    VIDEO_HEIGHT * 0.065 * 25 / VIDEO_FPS
)


class GapTolerantCounter(BidirectionalCounter):

    def __init__(self, allowed_gap=0, **kwargs):

        super().__init__(**kwargs)

        self.allowed_gap = allowed_gap

    def update(
        self,
        track_id,
        point,
        frame_index,
        timestamp=0.0
    ):

        state = self.track_states.get(track_id)

        if state is not None:

            gap = frame_index - state.last_seen

            if (
                1 < gap <= self.allowed_gap + 1
                and state.stable_side != 0
                and state.pending_side != 0
                and self.get_stable_side(point)
                == state.pending_side
            ):

                # Preserve pending evidence only when
                # the returning observation agrees
                # with the pending crossing direction.

                state.last_seen = frame_index - 1

        return super().update(
            track_id,
            point,
            frame_index,
            timestamp
        )


def run_experiment(
    frames,
    history,
    confirmation,
    tolerance,
    allowed_gap
):

    counter = GapTolerantCounter(
        allowed_gap=allowed_gap,
        line_start=LINE_START,
        line_end=LINE_END,
        entry_direction="positive_to_negative",
        tolerance=tolerance,
        max_missing_frames=60,
        confirmation_frames=confirmation,
        smoothing_alpha=0.85,
        min_track_age=2,
        initial_confirmation_frames=3,
        frame_width=VIDEO_WIDTH,
        edge_margin=51,
        edge_confirmation_frames=5,
        stability_margin=0
    )

    stabilizer = TrajectoryStabilizer(
        history_size=history,
        max_jump=MAX_JUMP,
        max_missing_frames=60,
        recovery_frames=3
    )

    for frame_index in range(
        1,
        max(frames, default=0) + 1
    ):

        timestamp = (
            frame_index - 1
        ) / VIDEO_FPS

        for person in frames.get(frame_index, []):

            track_id = person["track_id"]

            filtered_point = stabilizer.update(
                track_id=track_id,
                point=person["foot_point"],
                frame_index=frame_index
            )

            if filtered_point is not None:

                counter.update(
                    track_id=track_id,
                    point=filtered_point,
                    frame_index=frame_index,
                    timestamp=timestamp
                )

            else:

                state = stabilizer.states.get(track_id)

                if (
                    state is not None
                    and state.rejected_frames == 0
                ):

                    counter.track_states.pop(
                        track_id,
                        None
                    )

        counter.cleanup(frame_index)
        stabilizer.cleanup(frame_index)

    return (
        counter.get_counts(),
        counter.events,
        stabilizer.rejected_count
    )


def signature(events):

    return [
        (
            int(event["track_id"]),
            event["direction"],
            int(event["frame"])
        )
        for event in events
    ]


def main():

    start = time.perf_counter()

    print("PeopleFlow AI - Gap Tolerance Experiments")

    frames = load_trajectories(TRAJECTORY_PATH)

    with open(
        EVENTS_PATH,
        encoding="utf-8-sig",
        newline=""
    ) as file:

        expected = list(csv.DictReader(file))

    # Verify original production behaviour

    counts, events, rejected = run_experiment(
        frames,
        history=5,
        confirmation=3,
        tolerance=21,
        allowed_gap=0
    )

    exact_match = (
        signature(events) == signature(expected)
        and rejected == 52
    )

    print("\n========== BASELINE ==========")

    print("Counts:", counts)
    print("Rejected positions:", rejected)
    print("Exact baseline match:", exact_match)

    if not exact_match:

        print("Baseline mismatch. Experiment stopped.")
        return

    baseline_keys = {
        (
            event["track_id"],
            event["direction"]
        )
        for event in events
    }

    configurations = list(product(
        [3, 5],          # Median history
        [2, 3],          # Confirmation frames
        [10, 15, 21],    # Effective tolerance
        [0, 1, 2, 3]     # Allowed missing frames
    ))

    results = []

    print("\n========== EXPERIMENTS ==========")

    for index, config in enumerate(
        configurations,
        start=1
    ):

        history, confirmation, tolerance, gap = config

        counts, events, rejected = run_experiment(
            frames,
            history,
            confirmation,
            tolerance,
            gap
        )

        event_keys = {
            (
                event["track_id"],
                event["direction"]
            )
            for event in events
        }

        added = event_keys - baseline_keys
        removed = baseline_keys - event_keys

        result = {
            "configuration": index,
            "history": history,
            "confirmation": confirmation,
            "tolerance": tolerance,
            "allowed_gap": gap,
            "in": counts["in"],
            "out": counts["out"],
            "total": counts["total"],
            "rejected": rejected,
            "added_id_directions": json.dumps(
                sorted(added)
            ),
            "removed_id_directions": json.dumps(
                sorted(removed)
            ),
            "events": json.dumps(events)
        }

        results.append(result)

        print(
            f"[{index}/{len(configurations)}] "
            f"History={history} "
            f"Confirm={confirmation} "
            f"Tolerance={tolerance} "
            f"Gap={gap} "
            f"IN={counts['in']} "
            f"OUT={counts['out']}"
        )

        if added:

            print("  Added ID/directions:", sorted(added))

        if removed:

            print("  Removed ID/directions:", sorted(removed))

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== SUMMARY ==========")

    print("Configurations tested:", len(results))

    print(
        "Execution time:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved:", OUTPUT_PATH)

    print(
        "Additional crossings require visual verification."
    )


if __name__ == "__main__":
    main()