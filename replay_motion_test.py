from pathlib import Path
from itertools import product
from collections import defaultdict
from statistics import median

import csv
import time

import replay_gap_test as replay

from src.motion_validator import MotionValidator


VIDEOS = [
    {
        "name": "Test 1",
        "path": "outputs/test1_baseline_annotated_trajectory.csv",
        "fps": 29.346,
        "line_y": 449
    },
    {
        "name": "Test 2",
        "path": "outputs/test2_exp3_annotated_trajectory.csv",
        "fps": 29.97002997002997,
        "line_y": 575
    },
    {
        "name": "Test 3",
        "path": "outputs/test3_accuracy_annotated_trajectory.csv",
        "fps": 25,
        "line_y": 449
    }
]


def load_motion_history(path, line_y):

    histories = defaultdict(list)

    with open(path, newline="", encoding="utf-8-sig") as file:

        for row in csv.DictReader(file):

            if row["status"] != "accepted":
                continue

            track_id = int(row["track_id"])
            frame = int(row["frame"])
            distance = float(row["raw_y"]) - line_y

            histories[track_id].append(
                (frame, distance)
            )

    for history in histories.values():
        history.sort()

    return histories


def smooth_distances(distances):

    return [
        median(distances[max(0, i - 2):i + 1])
        for i in range(len(distances))
    ]


def validate_events(
    events,
    histories,
    validator,
    window_frames
):

    accepted = []
    rejected = []

    for event in events:

        track_id = event["track_id"]
        frame = event["frame"]

        direction_sign = (
            -1 if event["direction"] == "IN" else 1
        )

        distances = [
            distance
            for position_frame, distance
            in histories.get(track_id, [])
            if frame - window_frames
            <= position_frame <= frame
        ]

        distances = smooth_distances(distances)

        result = validator.validate(
            distances,
            direction_sign
        )

        if result.valid:
            accepted.append(event)
        else:
            rejected.append({
                "track_id": track_id,
                "direction": event["direction"],
                "timestamp": event["timestamp"],
                "reason": result.reason,
                "displacement": round(
                    result.displacement, 2
                ),
                "consistency": round(
                    result.consistency, 3
                )
            })

    counts = {
        "in": sum(
            e["direction"] == "IN"
            for e in accepted
        ),
        "out": sum(
            e["direction"] == "OUT"
            for e in accepted
        ),
        "total": len(accepted)
    }

    return counts, accepted, rejected


def main():

    start = time.perf_counter()

    output_path = Path(
        "outputs/motion_validation_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prepared = []

    for video in VIDEOS:

        replay.VIDEO_FPS = video["fps"]

        replay.LINE_START = (
            0, video["line_y"]
        )

        replay.LINE_END = (
            1279, video["line_y"]
        )

        replay.MAX_JUMP = max(
            20,
            720 * 0.065 * 25 / video["fps"]
        )

        frames = replay.load_trajectories(
            video["path"]
        )

        baseline = replay.run_experiment(
            frames, 5, 3, 21, 0
        )

        candidate = replay.run_experiment(
            frames, 3, 2, 10, 0
        )

        histories = load_motion_history(
            video["path"],
            video["line_y"]
        )

        prepared.append({
            "video": video,
            "baseline": baseline,
            "candidate": candidate,
            "histories": histories
        })

        print(
            video["name"],
            "Baseline:", baseline[0],
            "Candidate:", candidate[0]
        )

    rows = []

    configurations = list(product(
        [20, 30, 40, 50],
        [0.60, 0.70, 0.80],
        [0.4, 0.7, 1.0]
    ))

    for number, settings in enumerate(
        configurations, start=1
    ):

        displacement, consistency, seconds = settings

        validator = MotionValidator(
            min_displacement=displacement,
            min_consistency=consistency,
            min_observations=5
        )

        print(
            f"\nConfiguration {number}: "
            f"Displacement={displacement}, "
            f"Consistency={consistency}, "
            f"Window={seconds}s"
        )

        for item in prepared:

            video = item["video"]

            window_frames = round(
                seconds * video["fps"]
            )

            counts, accepted, rejected = validate_events(
                item["candidate"][1],
                item["histories"],
                validator,
                window_frames
            )

            accepted_pairs = {
                (e["track_id"], e["direction"])
                for e in accepted
            }

            print(
                video["name"],
                counts,
                "Rejected:", len(rejected)
            )

            rows.append({
                "configuration": number,
                "video": video["name"],
                "displacement": displacement,
                "consistency": consistency,
                "window_seconds": seconds,
                "in": counts["in"],
                "out": counts["out"],
                "total": counts["total"],
                "accepted_events": str(accepted),
                "rejected_events": str(rejected),
                "id73_out_preserved": (
                    (73, "OUT") in accepted_pairs
                    if video["name"] == "Test 1"
                    else ""
                ),
                "id73_false_in_removed": (
                    (73, "IN") not in accepted_pairs
                    if video["name"] == "Test 1"
                    else ""
                )
            })

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n========== SUMMARY ==========")

    print(
        "Configurations tested:",
        len(configurations)
    )

    print("Video evaluations:", len(rows))

    print(
        "Execution time:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved:", output_path)


if __name__ == "__main__":
    main()