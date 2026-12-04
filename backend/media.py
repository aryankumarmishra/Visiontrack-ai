import io
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from inference.engine import detector
from tracking.calibration import GroundPlane
from tracking.session import TrafficSession

MAX_BYTES = 12 * 1024**2
MAX_PIXELS = 12_000_000
MAX_SECONDS = 20


async def read_upload(file: UploadFile, limit=MAX_BYTES):
    try:
        raw = await file.read(limit + 1)
        if len(raw) > limit:
            raise HTTPException(413, "File exceeds upload limit")
        return raw
    finally:
        await file.close()


def decode_image(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if (
                image.format not in ("JPEG", "PNG", "WEBP")
                or image.width * image.height > MAX_PIXELS
            ):
                raise HTTPException(422, "Use JPEG, PNG or WebP up to 12 megapixels")
            return cv2.cvtColor(
                np.asarray(ImageOps.exif_transpose(image).convert("RGB")),
                cv2.COLOR_RGB2BGR,
            )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(422, "Invalid image") from e


def video_result(raw, size, confidence, iou, stride, line):
    if raw[4:8] == b"ftyp":
        suffix = ".mp4"
    elif raw.startswith(b"\x1a\x45\xdf\xa3"):
        suffix = ".webm"
    else:
        raise HTTPException(422, "Use MP4 or WebM")
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
        temp.write(raw)
        temp.flush()
        return process_stream(temp.name, size, confidence, iou, stride, line, False)


def process_stream(source, size, confidence, iou, stride, line, live, calibration=None):
    cap = cv2.VideoCapture(
        source,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000],
    )
    try:
        if not cap.isOpened():
            raise HTTPException(422, "Could not open video stream")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if (
            not math.isfinite(fps)
            or fps <= 0
            or fps > 120
            or w * h > 1920 * 1080
            or (not live and count / fps > MAX_SECONDS + 0.1)
        ):
            raise HTTPException(
                422, "Video must be up to 20 seconds, 1080p and 120 FPS"
            )
        tracker = TrafficSession(line, fps / stride, confidence)
        projection = GroundPlane(calibration) if calibration else None
        start = monotonic()
        frames = []
        for index in range(min(2400, math.ceil(fps * MAX_SECONDS))):
            if monotonic() - start > 50:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride:
                continue
            pred = detector().run(frame, size, 0.1, iou)
            items = tracker.update(pred["detections"], frame.shape[1], frame.shape[0])
            if projection:
                projection.speeds(items, monotonic() - start if live else index / fps)
            frames.append(
                {
                    "time": round(index / fps, 3),
                    "detections": items,
                    "inference_ms": pred["inference_ms"],
                }
            )
            if len(frames) >= 90:
                break
        if not frames:
            raise HTTPException(422, "Video contains no decodable frames")
        return {
            "frames": frames,
            "summary": tracker.summary(),
            "last_time": frames[-1]["time"],
            "source_fps": fps,
            "limits": {"seconds": MAX_SECONDS, "sampled_frames": 90},
        }
    finally:
        cap.release()
