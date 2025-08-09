from __future__ import annotations

import os
import threading
import time
from typing import Generator, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string

try:
    from ultralytics import YOLO
except Exception as import_error:  # pragma: no cover
    YOLO = None  # type: ignore


APP_HOST = os.environ.get("APP_HOST", "0.0.0.0")
APP_PORT = int(os.environ.get("APP_PORT", "5000"))
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "960"))
FRAME_HEIGHT = int(os.environ.get("FRAME_HEIGHT", "540"))
MODEL_NAME = os.environ.get("POSE_MODEL", "yolov8n-pose.pt")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.25"))


class PoseEstimator:
    """Wrap YOLO pose model for inference."""

    def __init__(self, model_name: str, confidence_threshold: float) -> None:
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics not available. Please ensure 'ultralytics' is installed."
            )
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold

    def annotate(self, frame_bgr: np.ndarray) -> np.ndarray:
        results = self.model.predict(
            source=frame_bgr,
            verbose=False,
            conf=self.confidence_threshold,
            imgsz=max(frame_bgr.shape[0], frame_bgr.shape[1]),
        )[0]
        # results.plot() returns an annotated image in BGR
        return results.plot()


class CameraStream:
    """Thread-safe wrapper around cv2.VideoCapture for continuous frame grabbing."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self._opened = False

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        # Fallback to default backend if CAP_DSHOW is not available
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index)

        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {self.index}")

        # Try to set resolution; ignore failures
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        except Exception:
            pass

        with self.lock:
            self.capture = cap
            self._opened = True

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            if not self.capture:
                return None
            success, frame = self.capture.read()
        if not success:
            return None
        return frame

    def release(self) -> None:
        with self.lock:
            if self.capture:
                try:
                    self.capture.release()
                except Exception:
                    pass
                self.capture = None
            self._opened = False

    @property
    def is_open(self) -> bool:
        return self._opened


app = Flask(__name__)

# Lazy-init global singletons
_pose_estimator: Optional[PoseEstimator] = None
_camera_stream: Optional[CameraStream] = None


def get_pose_estimator() -> PoseEstimator:
    global _pose_estimator
    if _pose_estimator is None:
        _pose_estimator = PoseEstimator(MODEL_NAME, CONFIDENCE_THRESHOLD)
    return _pose_estimator


def get_camera_stream() -> CameraStream:
    global _camera_stream
    if _camera_stream is None:
        _camera_stream = CameraStream(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
        _camera_stream.open()
    elif not _camera_stream.is_open:
        _camera_stream.open()
    return _camera_stream


INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HelpingHand - Live Pose Estimation</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; padding: 0; background: #0b1020; color: #eef2ff; }
    header { padding: 16px 24px; font-weight: 700; letter-spacing: .3px; background: #0e1630; border-bottom: 1px solid #233; }
    main { display: grid; place-items: center; padding: 24px; }
    .card { background: #0f1a3a; padding: 16px; border-radius: 12px; border: 1px solid #22314b; box-shadow: 0 10px 30px rgba(0,0,0,.35); }
    .meta { display: flex; gap: 12px; font-size: 12px; color: #a9b3d6; margin-bottom: 8px; }
    img { width: 100%; height: auto; max-width: 960px; border-radius: 8px; border: 1px solid #22314b; background: #080c1a; }
    .footer { text-align: center; color: #93a0c9; font-size: 12px; margin-top: 10px; }
    code { background: #0b132b; padding: 2px 6px; border-radius: 6px; }
  </style>
</head>
<body>
  <header>HelpingHand · Live Pose Estimation</header>
  <main>
    <div class="card">
      <div class="meta">
        <div>Model: <code>{{ model_name }}</code></div>
        <div>Camera: <code>{{ camera_index }}</code></div>
        <div>Confidence: <code>{{ confidence }}</code></div>
      </div>
      <img src="/video_feed" alt="Live Pose Stream" />
      <div class="footer">If the stream does not appear, check the camera index or see README troubleshooting.</div>
    </div>
  </main>
</body>
</html>
"""


@app.route("/")
def index() -> str:
    return render_template_string(
        INDEX_HTML,
        model_name=MODEL_NAME,
        camera_index=CAMERA_INDEX,
        confidence=CONFIDENCE_THRESHOLD,
    )


@app.route("/health")
def health() -> Response:
    status = {
        "camera_open": False,
        "model_loaded": False,
        "camera_index": CAMERA_INDEX,
        "model": MODEL_NAME,
    }
    try:
        pe = get_pose_estimator()
        status["model_loaded"] = pe is not None
    except Exception as e:  # pragma: no cover
        status["model_error"] = str(e)

    try:
        cs = get_camera_stream()
        status["camera_open"] = cs.is_open
    except Exception as e:  # pragma: no cover
        status["camera_error"] = str(e)

    return jsonify(status)


@app.route("/video_feed")
def video_feed() -> Response:
    def frame_generator() -> Generator[bytes, None, None]:
        try:
            camera = get_camera_stream()
            estimator = get_pose_estimator()
            # Warmup to reduce first-frame latency
            time.sleep(0.05)

            while True:
                frame_bgr = camera.read()
                if frame_bgr is None:
                    # Backoff briefly and try again
                    time.sleep(0.02)
                    continue

                annotated_bgr = estimator.annotate(frame_bgr)
                success, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not success:
                    continue
                jpg_bytes = buffer.tobytes()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n")
        finally:
            # Do not release here; keep a shared camera for subsequent connections
            pass

    return Response(frame_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    # Disable debug reloader to avoid double camera access on Windows
    app.run(host=APP_HOST, port=APP_PORT, debug=False, threaded=True)
