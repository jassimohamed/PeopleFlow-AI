import csv
import json
import time

from pathlib import Path
from itertools import product

from src.counter import BidirectionalCounter
from src.trajectory import TrajectoryStabilizer
from replay_trajectories import load_trajectories


# ==========================================
# VIDEO CONFIGURATION
# ==========================================

TRAJECTORY_PATH = Path(
    "outputs/test1_baseline_annotated_trajectory.csv"
)

EXPECTED_EVENTS_PATH = Path(
    "outputs/test1_baseline_events.csv"
)

OUTPUT_PATH = Path(
    "outputs/test1_optimization_results.csv"
)

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 29.346

LINE_START = (0, 449)
LINE_END = (1279, 449)

ENTRY_DIRECTION = "positive_to_negative"

EDGE_MARGIN = max(
    10,
    round(VIDEO_WIDTH * 0.04)
)

MAX_JUMP = max(
    20,
    VIDEO_HEIGHT * 0.065 * 25 / VIDEO_FPS
)

TIMESTAMP_TOLERANCE = 0.40


# ==========================================
# LOAD REFERENCE EVENTS
# ==========================================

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
                "frame": int(row["frame"]),
                "timestamp": float(row["timestamp"])
            })

    return events


# ==========================================
# EVALUATE EVENT AGREEMENT
# ==========================================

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

                candidates.append(
                    (difference, index)
                )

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
        "reference_precision": round(precision * 100, 2),
        "reference_recall": round(recall * 100, 2),
        "reference_f1": round(f1 * 100, 2),
        "mean_timing_error": round(
            timing_error / true_positives, 4
        ) if true_positives else None
    }


# ==========================================
# REPLAY COUNTING CONFIGURATION
# ==========================================

def run_configuration(
    frames,
    history_size,
    confirmation_frames,
    initial_confirmation_frames,
    smoothing_alpha,
    tolerance
):

    counter = BidirectionalCounter(
        line_start=LINE_START,
        line_end=LINE_END,
        entry_direction=ENTRY_DIRECTION,
        tolerance=tolerance,
        max_missing_frames=60,
        confirmation_frames=confirmation_frames,
        smoothing_alpha=smoothing_alpha,
        min_track_age=2,
        initial_confirmation_frames=(
            initial_confirmation_frames
        ),
        frame_width=VIDEO_WIDTH,
        edge_margin=EDGE_MARGIN,
        edge_confirmation_frames=5,
        stability_margin=0
    )

    stabilizer = TrajectoryStabilizer(
        history_size=history_size,
        max_jump=MAX_JUMP,
        max_missing_frames=60,
        recovery_frames=3
    )

    # Process every frame, including empty frames

    for frame_index in range(
        1,
        max(frames, default=0) + 1
    ):

        timestamp = (
            frame_index - 1
        ) / VIDEO_FPS

        people = frames.get(frame_index, [])

        for person in people:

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

                state = stabilizer.states.get(
                    track_id
                )

                if (
                    state is not None
                    and state.rejected_frames == 0
                ):

                    counter.track_states.pop(
                        track_id,
                        None
                    )

        # Same cleanup order as production

        counter.cleanup(frame_index)
        stabilizer.cleanup(frame_index)

    return (
        counter.get_counts(),
        counter.events,
        stabilizer.rejected_count
    )


# ==========================================
# VERIFY BASELINE
# ==========================================

def event_signature(events):

    return [
        (
            event["track_id"],
            event["direction"],
            event["frame"]
        )
        for event in events
    ]


def verify_baseline(frames, expected):

    counts, events, rejected = run_configuration(
        frames,
        history_size=5,
        confirmation_frames=3,
        initial_confirmation_frames=3,
        smoothing_alpha=0.85,
        tolerance=21
    )

    expected_in = sum(
        event["direction"] == "IN"
        for event in expected
    )

    expected_out = sum(
        event["direction"] == "OUT"
        for event in expected
    )

    print("\n========== BASELINE VERIFICATION ==========")

    print("Expected IN:", expected_in)
    print("Expected OUT:", expected_out)

    print("Replay IN:", counts["in"])
    print("Replay OUT:", counts["out"])

    print("Expected rejected positions: 136")
    print("Replay rejected positions:", rejected)

    exact_match = (
        event_signature(expected)
        == event_signature(events)
        and rejected == 136
    )

    print("Exact baseline match:", exact_match)

    print("\nReplay events:")

    for event in events:

        print(
            f"ID={event['track_id']} "
            f"{event['direction']} "
            f"Frame={event['frame']} "
            f"Time={event['timestamp']}"
        )

    if not exact_match:

        print(
            "\nWARNING: Replay does not exactly "
            "match production."
        )

        print(
            "Optimization stopped to prevent "
            "misleading results."
        )

    return exact_match


# ==========================================
# MAIN OPTIMIZATION
# ==========================================

def main():

    start_time = time.perf_counter()

    print("PeopleFlow AI - Counter Optimization")

    print("Trajectory file:", TRAJECTORY_PATH)

    print("Video FPS:", VIDEO_FPS)

    print("Maximum position jump:", round(MAX_JUMP, 4))

    print("Edge margin:", EDGE_MARGIN)

    print("Boundary:", LINE_START, "->", LINE_END)

    frames = load_trajectories(
        TRAJECTORY_PATH
    )

    expected = load_expected_events()

    print("Frames with detections:", len(frames))

    # Do not optimize until baseline is verified

    if not verify_baseline(frames, expected):

        return

    print("\n========== RUNNING EXPERIMENTS ==========")

    configurations = list(product(
        [3, 5, 7],          # History size
        [3, 5, 7, 9],       # Crossing confirmation
        [3],                # Initial confirmation
        [0.85],             # Smoothing alpha
        [15, 21, 25, 30]    # Effective tolerance
    ))

    results = []

    print(
        "Total configurations:",
        len(configurations)
    )

    for index, config in enumerate(
        configurations,
        start=1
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
            **evaluation,
            "events": json.dumps(events)
        }

        results.append(result)

        print(
            f"[{index}/{len(configurations)}] "
            f"History={history_size} "
            f"Confirm={confirmation_frames} "
            f"Tolerance={tolerance} "
            f"IN={counts['in']} "
            f"OUT={counts['out']}"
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

    # Find configurations with expected OUT count

    candidates = [
        result for result in results
        if result["out"] == 2
    ]

    print("\n========== CANDIDATE CONFIGURATIONS ==========")

    print(
        "Configurations with 2 OUT:",
        len(candidates)
    )

    for result in candidates:

        print(
            f"\nConfiguration {result['configuration']}: "
            f"History={result['history_size']} "
            f"Confirm={result['confirmation_frames']} "
            f"Tolerance={result['tolerance']} "
            f"IN={result['in']} "
            f"OUT={result['out']}"
        )

        events = json.loads(result["events"])

        for event in events:

            print(
                f"  ID={event['track_id']} "
                f"{event['direction']} "
                f"Time={event['timestamp']}"
            )

    print("\n========== OPTIMIZATION SUMMARY ==========")

    print(
        "Configurations tested:",
        len(configurations)
    )

    print(
        "Execution time:",
        round(time.perf_counter() - start_time, 2),
        "seconds"
    )

    print("Full report saved:", OUTPUT_PATH)

    print(
        "\nReference agreement is not actual accuracy."
    )

    print(
        "Candidate crossings require visual verification."
    )


if __name__ == "__main__":

    main()