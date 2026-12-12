import csv
import json
import time
import argparse

from pathlib import Path
from collections import defaultdict

from src.counter import BidirectionalCounter
from src.trajectory import TrajectoryStabilizer
from src.identity_manager import IdentityManager


def load_trajectories(csv_path):

    frames = defaultdict(list)

    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            frame_index = int(row["frame"])

            frames[frame_index].append({
                "track_id": int(row["track_id"]),
                "foot_point": (
                    float(row["raw_x"]),
                    float(row["raw_y"])
                ),
                "timestamp": float(row["timestamp"])
            })

    return frames


def replay(
    frames,
    use_identity_manager=False
):

    start_time = time.perf_counter()

    counter = BidirectionalCounter(
        line_start=(0, 449),
        line_end=(1279, 449),
        entry_direction="positive_to_negative",
        tolerance=21,
        max_missing_frames=60,
        confirmation_frames=3,
        smoothing_alpha=0.85,
        min_track_age=2,
        initial_confirmation_frames=3,
        frame_width=1280,
        edge_margin=51,
        edge_confirmation_frames=5,
        stability_margin=0
    )

    stabilizer = TrajectoryStabilizer(
        history_size=5,
        max_jump=46.8,
        max_missing_frames=60,
        recovery_frames=3
    )

    identity_manager = IdentityManager(
    max_gap=4,
    max_distance=15,
    ambiguity_margin=15,
    min_observations=6
)

    for frame_index in sorted(frames):

        people = frames[frame_index]

        if use_identity_manager:
            people = identity_manager.update(
                people,
                frame_index
            )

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

    elapsed = time.perf_counter() - start_time

    return {
        "identity_recovery": use_identity_manager,
        "counts": counter.get_counts(),
        "recovered_identities": (
            identity_manager.recovered_count
        ),
        "rejected_positions": (
            stabilizer.rejected_count
        ),
        "replay_time": round(elapsed, 3),
        "events": counter.events
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "csv_path",
        nargs="?",
        default=(
            "outputs/"
            "test3_accuracy_annotated_trajectory.csv"
        )
    )

    args = parser.parse_args()

    csv_path = Path(args.csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    print("Loading saved trajectory data...")

    frames = load_trajectories(csv_path)

    print("Frames with detections:", len(frames))

    print("\nRunning original counting algorithm...")

    baseline = replay(
        frames,
        use_identity_manager=False
    )

    print("\nRunning identity recovery algorithm...")

    improved = replay(
        frames,
        use_identity_manager=True
    )

    report = {
        "source": str(csv_path),
        "baseline": baseline,
        "experimental": improved
    }

    print("\n========== REPLAY REPORT ==========")

    print(json.dumps(report, indent=4))

    output_path = csv_path.with_name(
        csv_path.stem + "_replay.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    main()