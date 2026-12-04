"""Ground-plane speed in km/h for fixed cameras with measured ground control points."""

from collections import deque
import cv2
import numpy as np


class GroundPlane:
    def __init__(self, config):
        image = np.asarray(config["image"], np.float32)
        meters = np.asarray(config["meters"], np.float32)
        if (
            image.shape != (4, 2)
            or meters.shape != (4, 2)
            or not np.all(np.isfinite([image, meters]))
            or np.any((image < 0) | (image > 1))
        ):
            raise ValueError(
                "Expected four normalized image points and four corresponding metre coordinates"
            )
        self.matrix = cv2.getPerspectiveTransform(image, meters)
        if np.linalg.matrix_rank(self.matrix) < 3:
            raise ValueError("Degenerate camera calibration")
        self.last = {}

    def speeds(self, detections, time_seconds):
        for d in detections:
            if d["label"] not in ("car", "bus", "motorcycle", "truck"):
                continue
            x1, _, x2, y2 = d["box"]
            point = cv2.perspectiveTransform(
                np.array([[[(x1 + x2) / 2, y2]]], np.float32), self.matrix
            )[0, 0]
            history = self.last.setdefault(d["id"], deque())
            while history and time_seconds - history[0][0] > 2:
                history.popleft()
            if history and time_seconds - history[0][0] >= 0.4:
                t, start = history[0]
                speed = float(np.linalg.norm(point - start) / (time_seconds - t) * 3.6)
                if np.isfinite(speed):
                    d["speed_kmh"] = round(speed, 1)
            history.append((time_seconds, point))
