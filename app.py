import cv2
import json
import time
import hashlib
import tempfile
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
import imageio_ffmpeg

from pathlib import Path
from src.video_processor import VideoProcessor


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PeopleFlow AI",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #263449;
        padding: 20px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    .main-heading {
        font-size: 42px;
        font-weight: 800;
        color: #38bdf8;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 17px;
        margin-bottom: 25px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 45px;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "report": None,
    "processed_video": None,
    "video_hash": None,
    "workspace": None,
    "upload_key": 0,
    "processed_settings": None
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_time(seconds):

    seconds = max(0, int(seconds))

    minutes, seconds = divmod(seconds, 60)

    hours, minutes = divmod(minutes, 60)

    if hours:

        return f"{hours}h {minutes}m {seconds}s"

    return f"{minutes}m {seconds}s"


def reset_application():

    workspace = st.session_state.workspace

    if workspace is not None:

        workspace.cleanup()

    st.session_state.report = None
    st.session_state.processed_video = None
    st.session_state.video_hash = None
    st.session_state.workspace = None
    st.session_state.processed_settings = None

    st.session_state.upload_key += 1

    st.rerun()


def get_video_metadata(video_path):

    cap = cv2.VideoCapture(str(video_path))

    try:

        if not cap.isOpened():

            raise ValueError("Unable to open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or width <= 0 or height <= 0:

            raise ValueError("Invalid video metadata.")

        return {
            "fps": fps,
            "width": width,
            "height": height,
            "frames": frames,
            "duration": frames / fps
        }

    finally:

        cap.release()


def get_preview_frame(video_path, seconds):

    cap = cv2.VideoCapture(str(video_path))

    try:

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            seconds * 1000
        )

        success, frame = cap.read()

        if not success:

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            success, frame = cap.read()

        if not success:

            raise ValueError(
                "Unable to read preview frame."
            )

        return frame

    finally:

        cap.release()


def draw_boundary_preview(
    frame,
    line_start,
    line_end,
    direction,
    tolerance
):

    frame = frame.copy()

    p1 = np.array(line_start, dtype=float)
    p2 = np.array(line_end, dtype=float)

    vector = p2 - p1

    length = np.linalg.norm(vector)

    if length == 0:

        return frame

    normal = np.array([
        -vector[1],
        vector[0]
    ]) / length

    offset = normal * tolerance

    polygon = np.array([
        p1 + offset,
        p2 + offset,
        p2 - offset,
        p1 - offset
    ], dtype=np.int32)

    overlay = frame.copy()

    cv2.fillPoly(
        overlay,
        [polygon],
        (0, 165, 255)
    )

    frame = cv2.addWeighted(
        overlay,
        0.20,
        frame,
        0.80,
        0
    )

    cv2.line(
        frame,
        line_start,
        line_end,
        (0, 255, 255),
        3
    )

    midpoint = (p1 + p2) / 2

    if direction == "positive_to_negative":

        normal = -normal

    arrow_length = max(
        35,
        frame.shape[0] * 0.09
    )

    arrow_start = midpoint - normal * arrow_length
    arrow_end = midpoint + normal * arrow_length

    start = tuple(arrow_start.astype(int))
    end = tuple(arrow_end.astype(int))

    cv2.arrowedLine(
        frame,
        start,
        end,
        (0, 255, 0),
        3,
        tipLength=0.25
    )

    cv2.putText(
        frame,
        "IN",
        (end[0] + 10, end[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return frame


def convert_to_browser_video(
    input_path,
    output_path
):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Browser video conversion failed: "
            + result.stderr[-500:]
        )

    return output_path


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<p class="main-heading">PeopleFlow AI</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Intelligent People Detection, Tracking '
    'and Bidirectional Counting'
    '</p>',
    unsafe_allow_html=True
)

st.caption(
    "YOLO11 • BoT-SORT • Computer Vision "
    "• Trajectory Stabilization"
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("Configuration")

    uploaded_file = st.file_uploader(
        "Upload surveillance video",
        type=["mp4"],
        key=f"upload_{st.session_state.upload_key}",
        help="Upload an MP4 video containing people."
    )

    st.divider()

    st.subheader("AI processing")

    processing_mode = st.selectbox(
        "Processing mode",
        ["Fast", "Balanced"],
        index=1
    )

    if processing_mode == "Fast":

        image_size = 640

        st.caption(
            "YOLO11n · 640px inference. "
            "Lower processing time."
        )

    else:

        image_size = 960

        st.caption(
            "YOLO11n · 960px inference. "
            "Better detail for small or distant people."
        )

    confidence = st.slider(
        "Detection confidence",
        min_value=0.10,
        max_value=0.70,
        value=0.15,
        step=0.05
    )

    st.divider()

    st.subheader("Counting boundary")

    boundary_type = st.selectbox(
        "Boundary type",
        ["Horizontal", "Vertical", "Custom"]
    )

    if boundary_type == "Horizontal":

        line_position = st.slider(
            "Vertical position (%)",
            0.0,
            100.0,
            62.5,
            0.5
        )

        direction_label = st.radio(
            "Entry direction",
            ["Bottom to top", "Top to bottom"]
        )

        entry_direction = (
            "positive_to_negative"
            if direction_label == "Bottom to top"
            else "negative_to_positive"
        )

    elif boundary_type == "Vertical":

        line_position = st.slider(
            "Horizontal position (%)",
            0.0,
            100.0,
            50.0,
            0.5
        )

        direction_label = st.radio(
            "Entry direction",
            ["Left to right", "Right to left"]
        )

        entry_direction = (
            "positive_to_negative"
            if direction_label == "Left to right"
            else "negative_to_positive"
        )

    else:

        st.caption(
            "Set the start and end coordinates "
            "as percentages of the video."
        )

        x1 = st.slider("Start X (%)", 0, 100, 0)
        y1 = st.slider("Start Y (%)", 0, 100, 50)

        x2 = st.slider("End X (%)", 0, 100, 100)
        y2 = st.slider("End Y (%)", 0, 100, 50)

        direction_label = st.radio(
            "Entry direction",
            ["Negative to positive",
             "Positive to negative"]
        )

        entry_direction = (
            "negative_to_positive"
            if direction_label == "Negative to positive"
            else "positive_to_negative"
        )

    tolerance = st.slider(
        "Boundary tolerance (pixels)",
        min_value=5,
        max_value=40,
        value=15,
        step=1,
        help="Reduces repeated counting near the boundary."
    )

    anchor_label = st.selectbox(
        "Tracking anchor",
        ["Foot point", "Center"]
    )

    anchor = (
        "foot_point"
        if anchor_label == "Foot point"
        else "center"
    )

    st.divider()

    if st.button(
        "Reset application",
        use_container_width=True
    ):

        reset_application()

    st.caption(
        "PeopleFlow AI | AI Developer Assessment"
    )


# ==========================================
# EMPTY STATE
# ==========================================

if uploaded_file is None:

    col1, col2, col3 = st.columns(3)

    col1.metric("People IN", 0)
    col2.metric("People OUT", 0)
    col3.metric("Total crossings", 0)

    st.info(
        "Upload an MP4 video using the sidebar "
        "to start your analysis."
    )

    st.subheader("How it works")

    a, b, c = st.columns(3)

    with a:

        st.markdown("### 01 — Detect")

        st.write(
            "YOLO11 identifies people in every "
            "decoded video frame."
        )

    with b:

        st.markdown("### 02 — Track")

        st.write(
            "BoT-SORT assigns tracking IDs and "
            "maintains pedestrian trajectories."
        )

    with c:

        st.markdown("### 03 — Count")

        st.write(
            "Our custom counting engine records "
            "completed directional boundary crossings."
        )

    st.divider()

    st.caption(
        "Use only footage you are authorized to process."
    )

    st.stop()


# ==========================================
# PREPARE UPLOADED VIDEO
# ==========================================

video_bytes = uploaded_file.getvalue()

current_hash = hashlib.sha256(
    video_bytes
).hexdigest()

if current_hash != st.session_state.video_hash:

    old_workspace = st.session_state.workspace

    if old_workspace is not None:

        old_workspace.cleanup()

    st.session_state.workspace = (
        tempfile.TemporaryDirectory(
            prefix="peopleflow_"
        )
    )

    st.session_state.video_hash = current_hash
    st.session_state.report = None
    st.session_state.processed_video = None
    st.session_state.processed_settings = None

    workspace = Path(
        st.session_state.workspace.name
    )

    input_path = workspace / "input.mp4"

    input_path.write_bytes(video_bytes)


workspace = Path(
    st.session_state.workspace.name
)

input_path = workspace / "input.mp4"

output_path = workspace / "annotated.mp4"

browser_path = workspace / "browser_video.mp4"


# ==========================================
# VIDEO VALIDATION
# ==========================================

try:

    metadata = get_video_metadata(input_path)

except Exception as error:

    st.error(f"Video validation failed: {error}")

    st.stop()


width = metadata["width"]
height = metadata["height"]
duration = metadata["duration"]


# ==========================================
# VIDEO INFORMATION
# ==========================================

st.subheader("Video information")

info1, info2, info3, info4 = st.columns(4)

info1.metric(
    "Resolution",
    f"{width} × {height}"
)

info2.metric(
    "Duration",
    f"{duration:.1f}s"
)

info3.metric(
    "Frame rate",
    f'{metadata["fps"]:.1f} FPS'
)

info4.metric(
    "File size",
    f"{len(video_bytes) / (1024 ** 2):.2f} MB"
)


# ==========================================
# CALCULATE COUNTING BOUNDARY
# ==========================================

if boundary_type == "Horizontal":

    y = round(
        (height - 1) * line_position / 100
    )

    line_start = (0, y)

    line_end = (width - 1, y)

elif boundary_type == "Vertical":

    x = round(
        (width - 1) * line_position / 100
    )

    line_start = (x, 0)

    line_end = (x, height - 1)

else:

    line_start = (
        round((width - 1) * x1 / 100),
        round((height - 1) * y1 / 100)
    )

    line_end = (
        round((width - 1) * x2 / 100),
        round((height - 1) * y2 / 100)
    )


valid_boundary = line_start != line_end

effective_tolerance = (
    tolerance + max(3, round(height * 0.008))
)

current_settings = {
    "model": "YOLO11n",
    "mode": processing_mode,
    "image_size": image_size,
    "confidence": confidence,
    "line_start": line_start,
    "line_end": line_end,
    "entry_direction": entry_direction,
    "tolerance": tolerance,
    "anchor": anchor
}


# ==========================================
# VIDEO AND BOUNDARY PREVIEW
# ==========================================

st.divider()

left, right = st.columns(2)

with left:

    st.subheader("Original video")

    st.video(video_bytes, format="video/mp4")

with right:

    st.subheader("Counting boundary preview")

    preview_max = max(
        0.0,
        duration - (1 / metadata["fps"])
    )

    if preview_max >= 0.1:

        preview_time = st.slider(
            "Preview timestamp (seconds)",
            min_value=0.0,
            max_value=float(preview_max),
            value=min(5.0, float(preview_max)),
            step=0.1
        )

    else:

        preview_time = 0.0

    try:

        preview_frame = get_preview_frame(
            input_path,
            preview_time
        )

        preview_frame = draw_boundary_preview(
            preview_frame,
            line_start,
            line_end,
            entry_direction,
            effective_tolerance
        )

        st.image(
            cv2.cvtColor(
                preview_frame,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.caption(
            "Yellow: counting boundary | "
            "Orange: tolerance zone | "
            "Green arrow: IN direction"
        )

    except Exception as error:

        st.warning(
            f"Preview unavailable: {error}"
        )


if not valid_boundary:

    st.error(
        "The boundary start and end points "
        "must be different."
    )


# ==========================================
# START PROCESSING
# ==========================================

st.divider()

st.subheader("AI video analysis")

st.caption(
    "CPU processing may take several minutes. "
    "Keep this browser tab open."
)

start_processing = st.button(
    "Start AI processing",
    type="primary",
    use_container_width=True,
    disabled=not valid_boundary
)


if start_processing:

    st.session_state.report = None
    st.session_state.processed_video = None
    st.session_state.processed_settings = None

    progress_bar = st.progress(0)

    status_text = st.empty()

    details_text = st.empty()

    metric1, metric2, metric3 = st.columns(3)

    live_in = metric1.empty()
    live_out = metric2.empty()
    live_total = metric3.empty()

    live_in.metric("People IN", 0)
    live_out.metric("People OUT", 0)
    live_total.metric("Total crossings", 0)

    last_ui_update = [0.0]

    def update_progress(data):

        now = time.monotonic()

        if now - last_ui_update[0] < 0.5:

            return

        last_ui_update[0] = now

        progress = max(
            0.0,
            min(float(data["progress"]), 1.0)
        )

        progress_bar.progress(progress)

        status_text.markdown(
            f'**Processing: {progress * 100:.1f}%**'
        )

        details_text.caption(
            f'Frames: {data["processed"]}'
            f' / {data["total"]} | '
            f'Speed: {data["fps"]:.2f} FPS | '
            f'Elapsed: {format_time(data["elapsed"])} | '
            f'ETA: {format_time(data["eta"])}'
        )

        counts = data["counts"]

        live_in.metric(
            "People IN",
            counts["in"]
        )

        live_out.metric(
            "People OUT",
            counts["out"]
        )

        live_total.metric(
            "Total crossings",
            counts["total"]
        )


    try:

        status_text.info(
            "Initializing YOLO11 and BoT-SORT..."
        )

        processor = VideoProcessor(
            confidence=confidence,
            image_size=image_size
        )

        report = processor.process(
            input_path=input_path,
            output_path=output_path,
            line_start=line_start,
            line_end=line_end,
            entry_direction=entry_direction,
            tolerance=tolerance,
            anchor=anchor,
            progress_callback=update_progress,
            preview=False
        )

        progress_bar.progress(1.0)

        st.session_state.report = report

        st.session_state.processed_settings = (
            current_settings.copy()
        )

        status_text.info(
            "Preparing browser-compatible video..."
        )

        try:

            convert_to_browser_video(
                output_path,
                browser_path
            )

            st.session_state.processed_video = str(
                browser_path
            )

        except Exception as conversion_error:

            st.warning(
                f"Video conversion failed: "
                f"{conversion_error}. "
                "The original annotated video "
                "is available for download."
            )

        status_text.success(
            "Video analysis completed successfully."
        )

        details_text.empty()

        live_in.empty()
        live_out.empty()
        live_total.empty()

    except Exception as error:

        status_text.error("Processing failed.")

        st.error(str(error))


# ==========================================
# FINAL RESULTS
# ==========================================

report = st.session_state.report

if report is not None:

    st.divider()

    st.header("Analysis results")

    if (
        st.session_state.processed_settings
        != current_settings
    ):

        st.warning(
            "Configuration has changed. "
            "The results below belong to the previous "
            "processing settings. Run the analysis again "
            "to apply your changes."
        )

    counts = report["counts"]

    result1, result2, result3 = st.columns(3)

    result1.metric(
        "People IN",
        counts["in"]
    )

    result2.metric(
        "People OUT",
        counts["out"]
    )

    result3.metric(
        "Total crossings",
        counts["total"]
    )

    st.caption(
        "Counts represent completed crossings, "
        "not unique individuals."
    )

    if (
        report["frames_processed"]
        != report["total_frames"]
    ):

        st.warning(
            "Decoded frame count differs from the "
            "video metadata. "
            f'Processed {report["frames_processed"]} '
            f'of {report["total_frames"]} reported frames.'
        )

    st.subheader("Annotated video")

    if st.session_state.processed_video:

        st.video(
            st.session_state.processed_video,
            format="video/mp4"
        )

    else:

        st.info(
            "Browser playback is unavailable. "
            "Download the annotated video below."
        )


    # ======================================
    # PERFORMANCE METRICS
    # ======================================

    st.subheader("Processing performance")

    p1, p2, p3, p4 = st.columns(4)

    p1.metric(
        "Processing time",
        format_time(report["processing_time"])
    )

    p2.metric(
        "Processing speed",
        f'{report["processing_fps"]:.2f} FPS'
    )

    p3.metric(
        "Frames processed",
        report["frames_processed"]
    )

    p4.metric(
        "Hardware",
        report["device"]
    )

    with st.expander("Technical diagnostics"):

        st.write(
            "Model:",
            "YOLO11n"
        )

        st.write(
            "Tracker:",
            "BoT-SORT"
        )

        st.write(
            "Rejected tracking positions:",
            report.get("rejected_positions", 0)
        )

        st.write(
            "Effective boundary tolerance:",
            report.get("effective_tolerance")
        )

        st.write(
            "Side-entry protection margin:",
            report.get("edge_margin")
        )

        st.json(
            st.session_state.processed_settings
        )


    # ======================================
    # CROSSING EVENTS
    # ======================================

    st.divider()

    st.subheader("Crossing timeline")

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

    if not events_df.empty:

        timeline = pd.concat(
            [
                pd.DataFrame([{
                    "timestamp": 0.0,
                    "in_count": 0,
                    "out_count": 0
                }]),
                events_df[[
                    "timestamp",
                    "in_count",
                    "out_count"
                ]]
            ],
            ignore_index=True
        )

        timeline = (
            timeline
            .groupby("timestamp", as_index=False)
            .last()
            .sort_values("timestamp")
        )

        end_time = (
            report["frames_processed"]
            / report["video_fps"]
        )

        timeline = pd.concat(
            [
                timeline,
                pd.DataFrame([{
                    "timestamp": end_time,
                    "in_count": counts["in"],
                    "out_count": counts["out"]
                }])
            ],
            ignore_index=True
        )

        timeline = timeline.rename(
            columns={
                "timestamp": "Time (seconds)",
                "in_count": "IN",
                "out_count": "OUT"
            }
        )

        st.line_chart(
            timeline,
            x="Time (seconds)",
            y=["IN", "OUT"],
            color=["#22c55e", "#ef4444"]
        )

        st.subheader("Crossing event log")

        direction_filter = st.selectbox(
            "Filter events",
            ["All events", "IN", "OUT"]
        )

        filtered_events = events_df.copy()

        if direction_filter != "All events":

            filtered_events = filtered_events[
                filtered_events["direction"]
                == direction_filter
            ]

        st.dataframe(
            filtered_events,
            use_container_width=True,
            hide_index=True,
            column_config={
                "track_id": "Tracking ID",
                "direction": "Direction",
                "frame": "Frame",
                "timestamp": st.column_config.NumberColumn(
                    "Timestamp (s)",
                    format="%.3f"
                ),
                "in_count": "Cumulative IN",
                "out_count": "Cumulative OUT"
            }
        )

    else:

        st.info(
            "No completed boundary crossings "
            "were detected."
        )


    # ======================================
    # DOWNLOAD REPORTS
    # ======================================

    st.divider()

    st.subheader("Export results")

    d1, d2, d3 = st.columns(3)

    download_path = Path(
        st.session_state.processed_video
        or report["output_path"]
    )

    if download_path.exists():

        d1.download_button(
            "Download annotated video",
            data=download_path.read_bytes(),
            file_name="peopleflow_annotated.mp4",
            mime="video/mp4",
            use_container_width=True
        )

    d2.download_button(
        "Download event CSV",
        data=events_df.to_csv(index=False),
        file_name="peopleflow_events.csv",
        mime="text/csv",
        use_container_width=True
    )

    export_report = {
        key: value
        for key, value in report.items()
        if key not in (
            "output_path",
            "trajectory_log"
        )
    }

    export_report["configuration"] = (
        st.session_state.processed_settings
    )

    d3.download_button(
        "Download JSON report",
        data=json.dumps(
            export_report,
            indent=4
        ),
        file_name="peopleflow_report.json",
        mime="application/json",
        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "PeopleFlow AI — Developed by Jassim | "
    "YOLO11n + BoT-SORT + Custom Counting Engine"
)

st.caption(
    "AI-generated counts may be affected by "
    "occlusion, missed detections and tracking errors."
)