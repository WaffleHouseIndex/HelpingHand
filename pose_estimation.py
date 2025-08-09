from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None  # type: ignore


class PoseEstimator:
    """YOLO Pose wrapper to annotate frames with keypoints and skeletons."""

    def __init__(self, model_name: str = "yolo11n-pose.pt", confidence_threshold: float = 0.25) -> None:
        if YOLO is None:
            raise RuntimeError("Ultralytics not available. Please install 'ultralytics'.")
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold

    def annotate(self, frame_bgr: np.ndarray) -> np.ndarray:
        results = self.model.predict(
            source=frame_bgr,
            verbose=False,
            conf=self.confidence_threshold,
            imgsz=max(frame_bgr.shape[0], frame_bgr.shape[1]),
        )[0]
        return results.plot()


class CameraStream:
    """Thread-safe cv2.VideoCapture wrapper for continuous frame grabbing."""

    def __init__(self, index: int = 0, width: int = 960, height: int = 540) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self._opened = False

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {self.index}")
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


__all__ = ["PoseEstimator", "CameraStream"]
