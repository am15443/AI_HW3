from huggingface_hub import hf_hub_download, list_repo_files
from ultralytics import YOLO
import zipfile
import os
import cv2

DATASET_DIR = "/Users/anubhutimathur/AI_HW3/drone_dataset"
VIDEO_DIR   = "/Users/anubhutimathur/AI_HW3"
OUTPUT_DIR  = "/Users/anubhutimathur/AI_HW3/detections"
REPO_ID     = "lgrzybowski/seraphim-drone-detection-dataset"

# Download & extract only batch_001
os.makedirs(DATASET_DIR, exist_ok=True)

files_to_download = [
    "train/images/batch_001.zip",
    "train/labels/batch_001.zip",
    "test/images/batch_001.zip",
    "test/labels/batch_001.zip",
]

for file_path in files_to_download:
    print(f"Downloading {file_path}...")
    local_zip = hf_hub_download(
        repo_id=REPO_ID,
        filename=file_path,
        repo_type="dataset",
        local_dir=DATASET_DIR
    )
    print(f"Extracting {file_path}...")
    extract_to = os.path.join(DATASET_DIR, os.path.dirname(file_path))
    with zipfile.ZipFile(local_zip, "r") as z:
        z.extractall(extract_to)
    print(f"  Done.")

# Write data.yaml
yaml_content = f"""
path: {DATASET_DIR}
train: train/images
val: test/images

nc: 1
names: ['drone']
"""

yaml_path = os.path.join(DATASET_DIR, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)
print(f"Wrote data.yaml to {yaml_path}")

# Fine-tune YOLOv8
model = YOLO("yolov8n.pt")
model.train(
    data=yaml_path,
    epochs=5,
    imgsz=640,
    batch=16,
    name="drone_detector",
    project="runs"
)

# Load best weights
model = YOLO("runs/drone_detector/weights/best.pt")

# Run detection on videos
os.makedirs(OUTPUT_DIR, exist_ok=True)
videos = ["drone_video_1.mp4", "drone_video_2.mp4"]

for video_file in videos:
    video_path = os.path.join(VIDEO_DIR, video_file)
    video_name = os.path.splitext(video_file)[0]

    if not os.path.exists(video_path):
        print(f"WARNING: {video_file} not found, skipping.")
        continue

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    saved = 0
    print(f"\nProcessing {video_file}...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=0.3, verbose=False)
        if len(results[0].boxes) > 0:
            out_path = os.path.join(OUTPUT_DIR, f"{video_name}_frame{frame_idx:05d}.jpg")
            cv2.imwrite(out_path, results[0].plot())
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"  {frame_idx} frames processed, {saved} detections saved.")

print(f"\nDone! Frames saved to: {OUTPUT_DIR}")