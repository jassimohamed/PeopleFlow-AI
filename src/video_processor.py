import cv2
import time
import csv

from pathlib import Path
from src.tracker import PersonTracker
from src.counter import BidirectionalCounter
from src.annotator import VideoAnnotator
from src.trajectory import TrajectoryStabilizer


class VideoProcessor:

    def __init__(
        self,
        confidence=0.25,
        image_size=640
    ):

        self.confidence = confidence
        self.image_size = image_size

    def process(
        self,
        input_path,
        output_path,
        line_start,
        line_end,
        entry_direction="negative_to_positive",
        tolerance=15,
        anchor="foot_point",
        progress_callback=None,
        preview=False
    ):

        if anchor not in ("foot_point", "center"):

            raise ValueError("Invalid tracking anchor")

        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():

            cap.release()

            raise RuntimeError("Unable to open input video")

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or width <= 0 or height <= 0:

            cap.release()

            raise ValueError("Invalid video metadata")

        for x, y in (line_start, line_end):

            if not (
                0 <= x < width
                and 0 <= y < height
            ):

                cap.release()

                raise ValueError(
                    "Counting line is outside the video"
                )

        try:

            tracker = PersonTracker(

                confidence=self.confidence,

                image_size=self.image_size
            )

            edge_margin = max(
                10,
                round(width * 0.04)
            )

            stability_margin = max(
                3,
                round(height * 0.008)
            )

            effective_tolerance = (
                tolerance + stability_margin
            )

            counter = BidirectionalCounter(

                line_start=line_start,

                line_end=line_end,

                entry_direction=entry_direction,

                tolerance=effective_tolerance,

                confirmation_frames=3,

                smoothing_alpha=0.85,

                min_track_age=2,

                max_missing_frames=60,

                initial_confirmation_frames=3,

                frame_width=width,

                edge_margin=edge_margin,

                edge_confirmation_frames=5,

                stability_margin=0
            )

            # Initialize trajectory stabilization
            stabilizer = TrajectoryStabilizer(

                history_size=5,

                max_jump=max(
                    20,
                    height * 0.065 * 25 / fps
                ),

                max_missing_frames=60,

                recovery_frames=3
            )

            annotator = VideoAnnotator()

            output_path = Path(output_path)

            output_path.parent.mkdir(

                parents=True,

                exist_ok=True
            )

            writer = cv2.VideoWriter(

                str(output_path),

                cv2.VideoWriter_fourcc(*"mp4v"),

                fps,

                (width, height)
            )

        except Exception:

            cap.release()

            raise

        if not writer.isOpened():

            cap.release()

            writer.release()

            raise RuntimeError(
                "Unable to create output video"
            )

        frame_index = 0

        start_time = time.perf_counter()

        cancelled = False

        debug_path = output_path.with_name(

            output_path.stem + "_trajectory.csv"
        )

        try:

            with open(
                debug_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as debug_file:

                debug_writer = csv.writer(debug_file)

                debug_writer.writerow([

                    "frame",
                    "timestamp",
                    "track_id",
                    "confidence",
                    "raw_x",
                    "raw_y",
                    "filtered_x",
                    "filtered_y",
                    "status",
                    "event"
                ])

                while True:

                    success, frame = cap.read()

                    if not success:

                        break

                    frame_index += 1

                    timestamp = (
                        frame_index - 1
                    ) / fps

                    tracks = tracker.track(frame)

                    for person in tracks:

                        track_id = person["track_id"]

                        x, y = person[anchor]

                        raw_point = (

                            max(0, min(width - 1, x)),

                            max(0, min(height - 1, y))
                        )

                        # Filter tracking position
                        filtered_point = stabilizer.update(

                            track_id=track_id,

                            point=raw_point,

                            frame_index=frame_index
                        )

                        event = None

                        # Count only accepted positions
                        if filtered_point is not None:

                            event = counter.update(

                                track_id=track_id,

                                point=filtered_point,

                                frame_index=frame_index,

                                timestamp=timestamp
                            )

                            status = "accepted"

                        else:

                            status = "rejected"

                            # Disarm old crossing history
                            # after trajectory reinitialization
                            trajectory_state = (
                                stabilizer.states[track_id]
                            )

                            if (
                                trajectory_state.rejected_frames
                                == 0
                            ):

                                counter.track_states.pop(
                                    track_id,
                                    None
                                )

                        # Record debugging information
                        debug_writer.writerow([

                            frame_index,

                            round(timestamp, 3),

                            track_id,

                            person["confidence"],

                            raw_point[0],

                            raw_point[1],

                            filtered_point[0]
                            if filtered_point is not None
                            else "",

                            filtered_point[1]
                            if filtered_point is not None
                            else "",

                            status,

                            event["direction"]
                            if event is not None
                            else ""
                        ])

                        # Display accepted counting point
                        state = counter.track_states.get(
                            track_id
                        )

                        if state is not None:

                            person["counting_point"] = tuple(

                                map(
                                    int,
                                    state.smoothed_point
                                )
                            )

                        else:

                            trajectory_state = (
                                stabilizer.states.get(
                                    track_id
                                )
                            )

                            person["counting_point"] = tuple(

                                map(
                                    int,
                                    trajectory_state.last_point
                                    if trajectory_state
                                    else raw_point
                                )
                            )

                    counter.cleanup(frame_index)

                    stabilizer.cleanup(frame_index)

                    annotated = annotator.annotate(

                        frame,

                        tracks,

                        counter
                    )

                    writer.write(annotated)

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    processing_fps = (

                        frame_index
                        / max(elapsed, 0.001)
                    )

                    if progress_callback:

                        progress_callback({

                            "processed": frame_index,

                            "total": total_frames,

                            "progress": min(

                                frame_index
                                / max(total_frames, 1),

                                1.0
                            ),

                            "fps": processing_fps,

                            "elapsed": elapsed,

                            "eta": max(

                                total_frames - frame_index,

                                0

                            ) / max(processing_fps, 0.001),

                            "counts": counter.get_counts()
                        })

                    if preview:

                        cv2.imshow(

                            "PeopleFlow AI",

                            annotated
                        )

                        if cv2.waitKey(1) & 0xFF == ord("q"):

                            cancelled = True

                            break

        finally:

            cap.release()

            writer.release()

            if preview:

                cv2.destroyAllWindows()

        elapsed = time.perf_counter() - start_time

        if frame_index == 0:

            raise RuntimeError(
                "No video frames processed"
            )

        return {

            "counts": counter.get_counts(),

            "events": counter.events,

            "processing_time": round(
                elapsed,
                2
            ),

            "processing_fps": round(

                frame_index
                / max(elapsed, 0.001),

                2
            ),

            "frames_processed": frame_index,

            "total_frames": total_frames,

            "video_fps": fps,

            "resolution": f"{width}x{height}",

            "device": tracker.get_device(),

            "output_path": str(output_path),

            "cancelled": cancelled,

            "edge_margin": edge_margin,

            "effective_tolerance": effective_tolerance,

            "rejected_positions": stabilizer.rejected_count,

            "trajectory_log": str(debug_path)
        }