"""Export the exact published YOLO11n checkpoint for server and browser inference."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
weights = ROOT / "models/yolo11n.pt"
weights.parent.mkdir(exist_ok=True)
if not weights.exists():
    urllib.request.urlretrieve(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        weights,
    )
if (
    hashlib.sha256(weights.read_bytes()).hexdigest()
    != "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
):
    raise ValueError("Checkpoint digest mismatch")
model = YOLO(weights)
export = model.export(
    format="onnx", imgsz=640, dynamic=True, simplify=False, opset=17, device="cpu"
)
assets = ROOT / "frontend/public"
shutil.copy2(export, assets / "yolo11n.onnx")
import json

(assets / "classes.json").write_text(json.dumps(list(model.names.values())))
