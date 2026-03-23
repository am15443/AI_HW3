# Drone Detection and Kalman Filter Tracking

A drone detection pipeline that takes in video footage and tracks them across frames using a Kalman filter.

# Tracked videos 

Video 1: https://youtu.be/PFC57Af8fzQ
Video 2: https://youtu.be/iFQXBf8ff5U


## Task 1: Drone Detection

### Dataset

The detector was trained on the [Seraphim Drone Detection Dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset) from HuggingFace. This dataset consolidates 23 open-source drone detection collections into a single standardized YOLO-format corpus.

- **Classes:** 1 (drone)
- **Total images:** 83,483
- **Train / Test split:** 75,134 / 8,349
- **Image size:** 640x640
- **License:** CC BY 4.0

This dataset was chosen because it labels the **drone itself** as the subject — not objects observed from a drone — which is exactly what the task requires.

### Model

**YOLOv8n** (nano) from Ultralytics, initialized from COCO-pretrained weights and fine-tuned for 5 epochs on the drone dataset.

Training configuration:
```
epochs=5
imgsz=640
batch=8
fraction=0.1      # 10% of dataset (~7,500 images)
device=mps        # Apple Silicon GPU
conf_threshold=0.4
```

### Running Detection

```bash
python3 detect_drones.py
```

Processes all `.mp4` files in `VIDEO_DIR` and saves frames containing at least one drone detection to `detections/`. Each saved frame has bounding boxes rendered on it.


## Task 2: Kalman Filter Tracking

### Filter Design

A linear Kalman filter with a **constant-velocity motion model** is implemented using `filterpy.kalman.KalmanFilter`.

**State vector:** `[cx, cy, vx, vy]`  
**Measurement vector:** `[cx, cy]`

| Matrix | Value | Description |
|--------|-------|-------------|
| F | constant velocity | State transition |
| H | observe cx, cy | Measurement function |
| R | 10 * I | Measurement noise |
| P | 100 * I | Initial uncertainty |
| Q | 0.1 * I | Process noise |

### Predict-Update Loop

For each frame:
1. **Predict** — advance state using `kf.predict()`
2. **Detect** — run YOLOv8n and extract highest-confidence bounding box center
3. **Update** — if detection found, correct with `kf.update([cx, cy])`
4. **Missing frames** — if there is no detection, continue predicting for up to `MAX_MISSING=5` frames before dropping the track

### Output Video

Each output video contains only frames where the drone is present and overlays:
- **Green rectangle** — raw detector bounding box
- **Red dot** — Kalman filter estimated center
- **Blue polyline** — full 2D trajectory up to the current frame

Videos are composed using OpenCV's `cv2.VideoWriter` and re-encoded with ffmpeg:

```bash
ffmpeg -i tracked_videos/drone_video_1_tracked.mp4 \
  -vcodec libx264 -crf 23 \
  tracked_videos/drone_video_1_tracked_final.mp4
```

### Running the Tracker

```bash
python3 track_drones.py
```

Processes all `.mp4` files in `VIDEO_DIR` and writes one tracked video per input to `tracked_videos/`.

## Failure Cases

- **False positives** — at conf=0.4, the detector occasionally fires on birds or high-contrast background regions. The Kalman filter provides some temporal suppression but does not eliminate these entirely.
- **Track re-initialization** — if the drone leaves the frame and re-enters, the tracker re-initializes from the next detection, causing a trajectory discontinuity.
- **Velocity model lag** — rapid direction changes cause the constant-velocity filter to lag for several frames until the update step corrects the estimate.
- **Limited fine-tuning** — only 5 epochs on 10% of the dataset were used due to compute constraints. A full training run would improve precision. 
