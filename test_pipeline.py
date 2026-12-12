import cv2
import json
import pandas as pd

from pathlib import Path
from src.video_processor import VideoProcessor


# ==========================================
# VIDEO CONFIGURATION
# ==========================================

VIDEO_PATH = Path("videos/test3_accuracy.mp4")
OUTPUT_PATH = Path(
    f"outputs/{VIDEO_PATH.stem}_annotated.mp4"
)

EVENT_LOG_PATH = Path(
    f"outputs/{VIDEO_PATH.stem}_events.csv"
)


# ==========================================
# COUNTING CONFIGURATION
# ==========================================

LINE_Y_RATIO = 0.625

ENTRY_DIRECTION = "positive_to_negative"

TOLERANCE = 15

ANCHOR = "foot_point"

CONFIDENCE = 0.15

IMAGE_SIZE = 960


def main():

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

        raise RuntimeError("Unable to open video")

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    cap.release()

    if fps <= 0 or width <= 0 or height <= 0:

        raise ValueError("Invalid video metadata")

    # Automatically calculate full-width boundary
    line_y = round(
        (height - 1) * LINE_Y_RATIO
    )

    LINE_START = (0, line_y)

    LINE_END = (width - 1, line_y)

    for x, y in (LINE_START, LINE_END):

        if not (0 <= x < width and 0 <= y < height):

            raise ValueError(
                "Counting line is outside the video"
            )

    print("Starting PeopleFlow AI...")

    print(f"Video: {VIDEO_PATH.name}")

    print(f"Video resolution: {width}x{height}")

    print(
        f"Video duration: {total_frames / fps:.2f} seconds"
    )

    print(
        f"Counting line: {LINE_START} -> {LINE_END}"
    )

    print(f"Entry direction: {ENTRY_DIRECTION}")

    print(f"Detection confidence: {CONFIDENCE}")

    print(f"Inference image size: {IMAGE_SIZE}")

    print("Press Q to stop processing.")

    processor = VideoProcessor(
        confidence=CONFIDENCE,
        image_size=IMAGE_SIZE
    )

    report = processor.process(
        input_path=str(VIDEO_PATH),
        output_path=str(OUTPUT_PATH),
        line_start=LINE_START,
        line_end=LINE_END,
        entry_direction=ENTRY_DIRECTION,
        tolerance=TOLERANCE,
        anchor=ANCHOR,
        preview=True
    )

    print("\n========== FINAL REPORT ==========")

    print(
        json.dumps(report, indent=4)
    )

    columns = [
        "track_id",
        "direction",
        "frame",
        "timestamp",
        "in_count",
        "out_count"
    ]

    events_df = pd.DataFrame(
        report["events"],
        columns=columns
    )

    events_df.to_csv(
        EVENT_LOG_PATH,
        index=False
    )

    print(f"\nAnnotated video saved: {OUTPUT_PATH}")

    print(f"Event log saved: {EVENT_LOG_PATH}")


if __name__ == "__main__":

    main()