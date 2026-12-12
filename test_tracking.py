
import cv2
import time

from src.tracker import PersonTracker


VIDEO_PATH = "videos/test1.mp4"

tracker = PersonTracker()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

print("Device:", tracker.get_device())
print("Starting people detection and tracking...")
print("Press Q to stop.")

start_time = time.perf_counter()
frame_count = 0

try:
    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        tracks = tracker.track(frame)
        frame_count += 1

        for person in tracks:
            x1, y1, x2, y2 = person["bbox"]
            track_id = person["track_id"]
            confidence = person["confidence"]
            foot_x, foot_y = person["foot_point"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"ID {track_id} | {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (foot_x, foot_y),
                5,
                (0, 255, 255),
                -1
            )

        elapsed = time.perf_counter() - start_time
        fps = frame_count / max(elapsed, 0.001)

        cv2.putText(
            frame,
            f"People: {len(tracks)} | FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("PeopleFlow AI - Tracking Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

elapsed = time.perf_counter() - start_time

print("\n--- PERFORMANCE REPORT ---")
print(f"Frames processed: {frame_count}")
print(f"Processing time: {elapsed:.2f} seconds")
print(f"Average FPS: {frame_count / max(elapsed, 0.001):.2f}")
print("Tracking test completed.")
