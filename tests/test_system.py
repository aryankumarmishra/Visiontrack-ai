import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend import state
from backend.app import app
from inference.engine import ROOT, decode, prepare
from training.data import validate_archive
from tracking.session import TrafficSession

CLIENT = TestClient(app)
IMAGE = (ROOT / "frontend/public/intersection.jpg").read_bytes()
S = {"X-Session": "d" * 32}


def test_letterbox_and_class_aware_nms():
    image = np.zeros((50, 100, 3), np.uint8)
    _, geom = prepare(image, 100)
    raw = np.array(
        [
            [
                [50, 50, 50],
                [50, 50, 50],
                [40, 40, 40],
                [20, 20, 20],
                [0.9, 0.8, 0.1],
                [0.2, 0.1, 0.8],
            ]
        ],
        np.float32,
    )
    result = decode(raw, geom, image.shape, ["car", "bus"], 0.35, 0.45)
    assert [d["label"] for d in result] == ["car", "bus"]
    assert result[0]["box"] == pytest.approx([0.3, 0.3, 0.7, 0.7], abs=0.0001)


def test_image_and_health():
    assert CLIENT.get("/health").json()["status"] == "ready"
    r = CLIENT.post(
        "/api/detect/image?size=640&confidence=.35",
        files={"file": ("photo.jpg", IMAGE)},
    )
    assert r.status_code == 200 and len(r.json()["detections"]) >= 4
    assert r.json()["processing_ms"] >= r.json()["inference_ms"] > 0
    assert (
        CLIENT.post(
            "/api/detect/image?size=111", files={"file": ("x.jpg", IMAGE)}
        ).status_code
        == 422
    )


def test_invalid_and_privileged(monkeypatch):
    assert (
        CLIENT.post(
            "/api/detect/image", files={"file": ("x.jpg", b"invalid")}
        ).status_code
        == 422
    )
    monkeypatch.setenv("ADMIN_TOKEN", "test-only-local")
    assert (
        CLIENT.post("/api/benchmark", json={"size": 320, "repeats": 3}).status_code
        == 403
    )
    assert (
        CLIENT.post(
            "/api/inspect", headers=S, files={"file": ("x.jpg", IMAGE)}
        ).status_code
        == 409
    )


def test_video_socket_and_private_history(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "DATA", tmp_path)
    path = str(tmp_path / "clip.mp4")
    frame = cv2.imdecode(np.frombuffer(IMAGE, np.uint8), cv2.IMREAD_COLOR)
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (frame.shape[1], frame.shape[0] - (frame.shape[0] % 2)),
    )
    for _ in range(8):
        writer.write(frame[: frame.shape[0] // 2 * 2])
    writer.release()
    r = CLIENT.post(
        "/api/detect/video?size=320&stride=2",
        headers=S,
        files={"file": ("clip.mp4", Path(path).read_bytes())},
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["frames"]) == 4 and r.json()["summary"]["unique"] > 0
    assert len(CLIENT.get("/api/reports", headers=S).json()) == 1
    assert CLIENT.get("/api/reports", headers={"X-Session": "a" * 32}).json() == []
    with CLIENT.websocket_connect("/ws/detection?size=320") as ws:
        ws.send_bytes(IMAGE)
        assert ws.receive_json()["summary"]["frames"] == 1


def test_dataset_validation(tmp_path):
    assert validate_archive(
        (ROOT / "frontend/public/surface-sample.zip").read_bytes(), tmp_path / "valid"
    ) == {"train": 24, "val": 8, "test": 8}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as a:
        a.writestr("data.yaml", "names: [scratch]")
        a.writestr("../escape.jpg", IMAGE)
    with pytest.raises(ValueError):
        validate_archive(buf.getvalue(), tmp_path / "invalid")


def test_crossing_direction_and_id():
    session = TrafficSession(line=0.5)
    for y in [0.35, 0.39, 0.43, 0.47, 0.51, 0.55, 0.59]:
        result = session.update(
            [
                {
                    "box": [0.2, y - 0.15, 0.5, y + 0.15],
                    "class_id": 2,
                    "label": "car",
                    "score": 0.9,
                }
            ],
            640,
            480,
        )
    assert session.summary()["unique"] == 1
    assert session.summary()["crossings"] == {"down": 1}
    assert len(result[0]["trail"]) == 7


def test_speed_requires_metric_projection():
    from tracking.calibration import GroundPlane

    m = GroundPlane(
        {
            "image": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "meters": [[0, 0], [10, 0], [10, 10], [0, 10]],
        }
    )
    car = {"label": "car", "id": 1, "box": [0.1, 0.3, 0.3, 0.6]}
    m.speeds([car], 0)
    assert "speed_kmh" not in car
    car["box"] = [0.3, 0.3, 0.5, 0.6]
    m.speeds([car], 1)
    assert car["speed_kmh"] == pytest.approx(7.2)
