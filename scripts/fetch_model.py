"""Install the published FP32 graph without adding large binary weights to Git."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "ce2fbcb6bc78762b1ad3a4dea150033549cfa06966cf8041e70508c99c8a3054"
URL = "https://github.com/aryankumarmishra/Visiontrack-ai/releases/download/model-v1/yolo11n.onnx"
target = ROOT / "models/yolo11n.onnx"
target.parent.mkdir(exist_ok=True)
if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != DIGEST:
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        urllib.request.urlretrieve(URL, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Model digest does not match the release")
        temp.chmod(0o644)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
shutil.copy(target, ROOT / "frontend/public/yolo11n.onnx")
print("Installed verified YOLO11n ONNX graph")
