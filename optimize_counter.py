import csv
import json
import time

from pathlib import Path
from itertools import product

from src.counter import BidirectionalCounter
from src.trajectory import TrajectoryStabilizer
from replay_trajectories import load_trajectories


TRAJECTORY_PATH = Path(
    "outputs/test3_accuracy_annotated_trajectory.csv"
)

EXPECTED_EVENTS_PATH = Path(
    "outputs/test3_accuracy_events.csv"
)

OUTPUT_PATH = Path(
    "outputs/counter_optimization_results.csv"
)

TIMESTAMP_TOLERANCE = 0.40


def load_expected_events():

    events = []

    with open(
        EXPECTED_EVENTS_PATH,
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            events.append({
                "track_id": int(row["track_id"]),
                "direction": row["direction"],
                "timestamp": float(row["timestamp"])
            })

    return events


def evaluate_events(expected, actual):

    matched = set()

    true_positives = 0
    timing_error = 0.0

    for event in expected:

        candidates = []

        for index, prediction in enumerate(actual):

            if index in matched:
                continue

            if prediction["direction"] != event["direction"]:
                continue

            if prediction["track_id"] != event["track_id"]:
                continue

            difference = abs(
                prediction["timestamp"]
                - event["timestamp"]
            )

            if difference <= TIMESTAMP_TOLERANCE:
                candidates.append((difference, index))

        if candidates:

            difference, index = min(candidates)

            matched.add(index)

            true_positives += 1
            timing_error += difference

    false_positives = len(actual) - true_positives

    false_negatives = len(expected) - true_positives

    precision = (
        true_positives / len(actual)
        if actual else 0
    )

    recall = (
        true_positives / len(expected)
        if expected else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "matched_events": true_positives,
        "extra_events": false_positives,
        "missed_events": false_negatives,
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "mean_timing_error": round(
            timing_error / true_positives, 4
        ) if true_positives else None
    }


def run_configuration(
    frames,
    history_size,
    confirmation_frames,
    initial_confirmation_frames,
    smoothing_alpha,
    tolerance
):

    counter = BidirectionalCounter(
        line_start=(0, 449),
        line_end=(1279, 449),
        entry_direction="positive_to_negative",
        tolerance=tolerance,
        max_missing_frames=60,
        confirmation_frames=confirmation_frames,
        smoothing_alpha=smoothing_alpha,
        min_track_age=2,
        initial_confirmation_frames=(
            initial_confirmation_frames
        ),
        frame_width=1280,
        edge_margin=51,
        edge_confirmation_frames=5,
        stability_margin=0
    )

    stabilizer = TrajectoryStabilizer(
        history_size=history_size,
        max_jump=46.8,
        max_missing_frames=60,
        recovery_frames=3
    )

    for frame_index in sorted(frames):

        for person in frames[frame_index]:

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
                    timestamp=person["timestamp"]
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

        stabilizer.cleanup(frame_index)

        counter.cleanup(frame_index)

    return (
        counter.get_counts(),
        counter.events,
        stabilizer.rejected_count
    )


def main():

    start_time = time.perf_counter()

    print("Loading saved trajectory data...")

    frames = load_trajectories(TRAJECTORY_PATH)

    expected = load_expected_events()

    print("Reference crossing events:", len(expected))

    configurations = list(product(
        [3, 5],          # History size
        [2, 3],          # Crossing confirmation
        [2, 3],          # Initial confirmation
        [0.85, 1.0],     # Smoothing alpha
        [15, 18, 21]     # Effective tolerance
    ))

    print(
        "Total configurations:",
        len(configurations)
    )

    results = []

    for index, config in enumerate(
        configurations, start=1
    ):

        (
            history_size,
            confirmation_frames,
            initial_confirmation_frames,
            smoothing_alpha,
            tolerance
        ) = config

        counts, events, rejected = run_configuration(
            frames,
            history_size,
            confirmation_frames,
            initial_confirmation_frames,
            smoothing_alpha,
            tolerance
        )

        evaluation = evaluate_events(
            expected,
            events
        )

        result = {
            "configuration": index,
            "history_size": history_size,
            "confirmation_frames": confirmation_frames,
            "initial_confirmation_frames": (
                initial_confirmation_frames
            ),
            "smoothing_alpha": smoothing_alpha,
            "tolerance": tolerance,
            "in": counts["in"],
            "out": counts["out"],
            "total": counts["total"],
            "rejected_positions": rejected,
            **evaluation
        }

        results.append(result)

        print(
            f"[{index}/{len(configurations)}] "
            f"IN={counts['in']} "
            f"OUT={counts['out']} "
            f"F1={evaluation['f1_score']}%"
        )

    # Rank by event agreement, then timing agreement.
    results.sort(
        key=lambda result: (
            -result["f1_score"],
            result["extra_events"],
            result["missed_events"],
            result["mean_timing_error"]
            if result["mean_timing_error"] is not None
            else float("inf")
        )
    )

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

    perfect_matches = [
        result for result in results
        if result["f1_score"] == 100
    ]

    print("\n========== OPTIMIZATION SUMMARY ==========")

    print(
        "Configurations tested:",
        len(configurations)
    )

    print(
        "Perfect reference matches:",
        len(perfect_matches)
    )

    print(
        "Execution time:",
        round(time.perf_counter() - start_time, 2),
        "seconds"
    )

    print("\n========== TOP 10 CONFIGURATIONS ==========")

    print(json.dumps(results[:10], indent=4))

    print("\nFull report saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()