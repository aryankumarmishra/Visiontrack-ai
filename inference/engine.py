"""YOLO11 raw-head ONNX execution, shared letterboxing and class-aware NMS."""

import ast
import os
import threading
import time
from pathlib import Path

try:
    import cv2
except ImportError:  # Lightweight serverless image profile
    cv2 = None
from PIL import Image
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.getenv("MODEL_PATH", ROOT / "models/yolo11n.onnx"))
THREADS = max(1, min(8, int(os.getenv("ORT_THREADS", "2"))))
if cv2 is not None:
    cv2.setNumThreads(1)


def prepare(image: np.ndarray, size: int, half: bool = False):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - rw) // 2, (size - rh) // 2
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[top : top + rh, left : left + rw] = (
        cv2.resize(image, (rw, rh))
        if cv2 is not None
        else np.asarray(
            Image.fromarray(image).resize((rw, rh), Image.Resampling.BILINEAR)
        )
    )
    blob = padded[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(blob, dtype=np.float16 if half else np.float32) / 255, (
        left,
        top,
        scale,
    )


def nms_numpy(boxes, scores, classes, threshold):
    xy = boxes.copy()
    xy[:, 2:] += xy[:, :2]
    areas = boxes[:, 2] * boxes[:, 3]
    order = np.argsort(-scores)
    chosen = []
    while order.size and len(chosen) < 200:
        best = order[0]
        chosen.append(best)
        rest = order[1:]
        edges = np.maximum(
            0,
            np.minimum(xy[best, 2:], xy[rest, 2:])
            - np.maximum(xy[best, :2], xy[rest, :2]),
        )
        intersection = edges[:, 0] * edges[:, 1]
        overlap = intersection / np.maximum(
            areas[best] + areas[rest] - intersection, 1e-9
        )
        order = rest[(classes[rest] != classes[best]) | (overlap <= threshold)]
    return chosen


def decode(raw, geometry, shape, names, confidence, iou):
    rows = raw[0].T
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), classes + 4]
    keep = scores >= confidence
    boxes, scores, classes = rows[keep, :4].copy(), scores[keep], classes[keep]
    if not len(boxes):
        return []
    left, top, scale = geometry
    boxes[:, :2] -= boxes[:, 2:] / 2
    chosen = (
        cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), scores.tolist(), classes.tolist(), confidence - 1e-6, iou
        )
        if cv2 is not None
        else nms_numpy(boxes, scores, classes, iou)
    )
    h, w = shape[:2]
    detections = []
    for idx in np.asarray(chosen).flatten()[:200]:
        x, y, bw, bh = boxes[idx]
        xyxy = (
            np.array([x - left, y - top, x + bw - left, y + bh - top])
            / scale
            / [w, h, w, h]
        ).clip(0, 1)
        if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
            detections.append(
                {
                    "class_id": int(classes[idx]),
                    "label": names[int(classes[idx])],
                    "score": round(float(scores[idx]), 4),
                    "box": xyxy.round(5).tolist(),
                }
            )
    return detections


class Detector:
    def __init__(self, path=MODEL, provider=None):
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        available = ort.get_available_providers()
        preferred = provider or os.getenv("ORT_PROVIDER", "auto")
        if preferred == "auto":
            preferred = (
                "CUDAExecutionProvider"
                if "CUDAExecutionProvider" in available
                else "CPUExecutionProvider"
            )
        providers = [
            p
            for p in dict.fromkeys([preferred, "CPUExecutionProvider"])
            if p in available
        ]
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        self.provider = self.session.get_providers()[0]
        if provider and self.provider != provider:
            raise RuntimeError(f"{provider} unavailable")
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.half = inp.type == "tensor(float16)"
        self.fixed_size = inp.shape[2] if isinstance(inp.shape[2], int) else None
        self.names = ast.literal_eval(
            self.session.get_modelmeta().custom_metadata_map["names"]
        )
        self.run(np.zeros((64, 64, 3), np.uint8), self.fixed_size or 320, 0.5, 0.5)

    def run(self, image, size=640, confidence=0.35, iou=0.45):
        start = time.perf_counter()
        blob, transform = prepare(image, self.fixed_size or size, self.half)
        ready = time.perf_counter()
        output = self.session.run(None, {self.input_name: blob})[0]
        inferred = time.perf_counter()
        boxes = decode(output, transform, image.shape, self.names, confidence, iou)
        return {
            "detections": boxes,
            "inference_ms": round((inferred - ready) * 1000, 2),
            "processing_ms": round((time.perf_counter() - start) * 1000, 2),
            "provider": self.provider,
            "width": image.shape[1],
            "height": image.shape[0],
        }


_models, _lock = {}, threading.Lock()


def detector(path=MODEL):
    path = Path(path)
    key = (path, path.stat().st_mtime_ns)
    with _lock:
        if key not in _models:
            for old in list(_models):
                if old[0] == path:
                    del _models[old]
            _models[key] = Detector(path)
        return _models[key]
