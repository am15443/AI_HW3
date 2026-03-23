import cv2
import os
import glob
import numpy as np
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter

# Paths
MODEL_PATH  = "/Users/anubhutimathur/Downloads/AI_HW3/runs/detect/runs/drone_detector/weights/best.pt"
VIDEO_DIR   = "/Users/anubhutimathur/Downloads/AI_HW3"
OUTPUT_DIR  = "/Users/anubhutimathur/Downloads/AI_HW3/tracked_videos"
CONF        = 0.4   # raised to reduce false positives
MAX_MISSING = 5     # frames to keep predicting without a detection

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Kalman Filter setup
def make_kalman():
    """
    State vector: [cx, cy, vx, vy]
    Measurement:  [cx, cy]
    """
    kf = KalmanFilter(dim_x=4, dim_z=2)

    # State transition: constant velocity model
    kf.F = np.array([[1, 0, 1, 0],
                     [0, 1, 0, 1],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=float)

    # Measurement function: observe cx, cy only
    kf.H = np.array([[1, 0, 0, 0],
                     [0, 1, 0, 0]], dtype=float)

    kf.R  *= 10    # measurement noise
    kf.P  *= 100   # initial uncertainty
    kf.Q  *= 0.1   # process noise

    return kf

# Helper function: best detection in frame
def get_best_detection(results):
    """Return (cx, cy, x1, y1, x2, y2) of highest-confidence box, or None."""
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None
    best = boxes[boxes.conf.argmax()]
    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy()
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return cx, cy, x1, y1, x2, y2

# Process each video
model = YOLO(MODEL_PATH)
video_files = glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))

if not video_files:
    print("No .mp4 files found!")

for video_path in video_files:
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\nProcessing {video_name}...")

    cap = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(OUTPUT_DIR, f"{video_name}_tracked.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    kf          = make_kalman()
    initialized = False
    missing     = 0
    trajectory  = []   # list of (cx, cy) estimated centers
    frame_idx   = 0
    frames_written = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results  = model(frame, conf=CONF, verbose=False)
        det      = get_best_detection(results)

        if not initialized:
            if det is not None:
                cx, cy, x1, y1, x2, y2 = det
                kf.x = np.array([[cx], [cy], [0.], [0.]])
                initialized = True
                missing = 0
        else:
            # Always predict first
            kf.predict()

            if det is not None:
                cx, cy, x1, y1, x2, y2 = det
                kf.update(np.array([[cx], [cy]]))
                missing = 0
            else:
                missing += 1

        # Only write frames where drone is present (detected or recently predicted)
        if initialized and missing <= MAX_MISSING:
            est_cx = float(kf.x[0])
            est_cy = float(kf.x[1])
            trajectory.append((int(est_cx), int(est_cy)))

            # Draw detector bounding box if we have a detection
            if det is not None:
                cx, cy, x1, y1, x2, y2 = det
                cv2.rectangle(frame,
                              (int(x1), int(y1)), (int(x2), int(y2)),
                              (0, 255, 0), 2)
                cv2.putText(frame, "drone", (int(x1), int(y1) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw Kalman estimated center
            cv2.circle(frame, (int(est_cx), int(est_cy)), 5, (0, 0, 255), -1)

            # Draw trajectory polyline
            if len(trajectory) >= 2:
                pts = np.array(trajectory, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], isClosed=False,
                              color=(255, 0, 0), thickness=2)

            writer.write(frame)
            frames_written += 1

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"  {frame_idx} frames processed, {frames_written} written to {out_path}")

print(f"\nDone! Tracked videos saved to: {OUTPUT_DIR}")