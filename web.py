from __future__ import annotations

import os
import time
from typing import Generator, Optional

import cv2
from flask import Flask, Response, jsonify, render_template_string

from pose_estimation import CameraStream, PoseEstimator

APP_HOST = os.environ.get("APP_HOST", "0.0.0.0")
APP_PORT = int(os.environ.get("APP_PORT", "5000"))
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "960"))
FRAME_HEIGHT = int(os.environ.get("FRAME_HEIGHT", "540"))
MODEL_NAME = os.environ.get("POSE_MODEL", "yolo11n-pose.pt")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.25"))

app = Flask(__name__)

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
        camera = get_camera_stream()
        estimator = get_pose_estimator()
        time.sleep(0.05)
        while True:
            frame_bgr = camera.read()
            if frame_bgr is None:
                time.sleep(0.02)
                continue
            annotated_bgr = estimator.annotate(frame_bgr)
            success, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not success:
                continue
            jpg_bytes = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n")

    return Response(frame_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host=APP_HOST, port=APP_PORT, debug=False, threaded=True) 