# HelpingHand · Live Pose Estimation (YOLO + Flask)

Live pose estimation from your computer's camera using YOLO Pose (Ultralytics) served via a simple Flask app.

## Prerequisites
- Windows 10/11 (or macOS/Linux)
- Python 3.10+ recommended
- A working webcam

## Setup

```powershell
# From the project root
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\pip install -r requirements.txt
```

If Torch fails to install automatically with Ultralytics, install a CPU build of torch first, then re-run the install:
```powershell
# Example for CPU-only; see https://pytorch.org/get-started/locally/
.\.venv\Scripts\pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
```

## Run
```powershell
.\.venv\Scripts\python pose_estimation.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Configuration
You can override defaults via environment variables:
- `APP_HOST` (default `0.0.0.0`)
- `APP_PORT` (default `5000`)
- `CAMERA_INDEX` (default `0`)
- `FRAME_WIDTH` (default `960`)
- `FRAME_HEIGHT` (default `540`)
- `POSE_MODEL` (default `yolov8n-pose.pt`)
- `CONF_THRESHOLD` (default `0.25`)

Example:
```powershell
$env:CAMERA_INDEX=1
$env:POSE_MODEL="yolov8s-pose.pt"
.\.venv\Scripts\python pose_estimation.py
```

## Troubleshooting
- If the page loads but no video appears:
  - Try a different `CAMERA_INDEX` (0, 1, 2...).
  - Close any other app using the camera.
  - Visit `http://127.0.0.1:5000/health` to see model/camera status.
- If you see an error about `ultralytics` or `torch`, ensure Torch is installed for your platform and Python version (see above).
- On Windows, the script attempts to use the `CAP_DSHOW` backend to improve camera reliability.

## Notes
- The first run will download the YOLO pose weights automatically.
- Performance depends on your hardware. Try a smaller model (e.g., `yolov8n-pose.pt`) for better FPS. 