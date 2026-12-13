import cv2
import json
import pandas as pd

from pathlib import Path
from src.video_processor import VideoProcessor


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

EXPERIMENT_NAME = "Test 2 - Experiment 3 - Lower Tracking Thresholds"

VIDEO_PATH = Path("videos/test2_accuracy.mp4")

OUTPUT_PATH = Path("outputs/test2_exp3_annotated.mp4")

EVENTS_PATH = Path("outputs/test2_exp3_events.csv")

REPORT_PATH = Path("outputs/test2_exp3_report.json")


# ==========================================
# COUNTING CONFIGURATION
# ==========================================

LINE_Y_RATIO = 0.80

ENTRY_DIRECTION = "positive_to_negative"

TOLERANCE = 15

ANCHOR = "foot_point"


# ==========================================
# DETECTION CONFIGURATION
# ==========================================

CONFIDENCE = 0.10

IMAGE_SIZE = 960


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Starting PeopleFlow AI...")
    print("Experiment:", EXPERIMENT_NAME)
    print("Video:", VIDEO_PATH.name)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open input video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("Invalid video metadata")

    duration = total_frames / fps

    # Full-width counting boundary

    line_y = round((height - 1) * LINE_Y_RATIO)

    LINE_START = (0, line_y)
    LINE_END = (width - 1, line_y)

    print(f"Video resolution: {width}x{height}")
    print(f"Video duration: {duration:.2f} seconds")
    print(f"Video FPS: {fps:.3f}")
    print(f"Counting line: {LINE_START} -> {LINE_END}")
    print("Entry direction:", ENTRY_DIRECTION)
    print("Detection confidence:", CONFIDENCE)
    print("Inference image size:", IMAGE_SIZE)
    print("Boundary tolerance:", TOLERANCE)
    print("Counting anchor:", ANCHOR)
    print("Press Q to stop processing.")

    # Initialize processor

    processor = VideoProcessor(
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    # Process video

    report = processor.process(
        input_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        line_start=LINE_START,
        line_end=LINE_END,
        entry_direction=ENTRY_DIRECTION,
        tolerance=TOLERANCE,
        anchor=ANCHOR,
        preview=True
    )

    # Display final report

    print("\n========== FINAL REPORT ==========")
    print(json.dumps(report, indent=4))

    # Save crossing events

    event_columns = [
        "track_id",
        "direction",
        "frame",
        "timestamp",
        "in_count",
        "out_count"
    ]

    events_df = pd.DataFrame(
        report["events"],
        columns=event_columns
    )

    events_df.to_csv(
        EVENTS_PATH,
        index=False
    )

    # Save JSON report

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    # Display output files

    print("\n========== OUTPUT FILES ==========")

    print("Annotated video saved:", OUTPUT_PATH)
    print("Event log saved:", EVENTS_PATH)
    print("JSON report saved:", REPORT_PATH)
    print("Trajectory log saved:", report.get("trajectory_log"))

    # Experiment summary

    print("\n========== EXPERIMENT SUMMARY ==========")

    print("Experiment:", EXPERIMENT_NAME)
    print("IN:", report["counts"]["in"])
    print("OUT:", report["counts"]["out"])
    print("Total:", report["counts"]["total"])
    print("Rejected positions:", report.get("rejected_positions", 0))
    print("Processing time:", report["processing_time"], "seconds")
    print("Processing FPS:", report["processing_fps"])
    print("Cancelled:", report["cancelled"])


if __name__ == "__main__":
    main()