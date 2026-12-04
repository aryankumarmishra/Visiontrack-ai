import asyncio
import importlib.util
import json
import logging
import os
import shutil
import threading
import time
import uuid
import zipfile
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import yaml
import onnxruntime as ort
import psutil
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, BeforeValidator

from backend.media import decode_image, process_stream, read_upload, video_result
from backend.state import DATA, admin, jobs, owner, record, reports
from benchmarks.measure import benchmark, gpu_stats
from inference.engine import MODEL, ROOT, detector
from tracking.session import TrafficSession
from training.data import validate_archive

logger = logging.getLogger("uvicorn.error")
slots = threading.BoundedSemaphore(1)
limits = defaultdict(deque)
rate_lock = threading.Lock()


def rate(key):
    now = time.monotonic()
    with rate_lock:
        if len(limits) > 2000:
            for old in list(limits):
                if not limits[old] or limits[old][-1] < now - 60:
                    del limits[old]
        hits = limits[key]
        while hits and hits[0] < now - 60:
            hits.popleft()
        if len(hits) >= 120:
            raise HTTPException(429, "Rate limit reached. Retry in one minute.")
        hits.append(now)


async def compute(fn, *args):
    def work():
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Inference worker is busy. Retry shortly.")
        try:
            return fn(*args)
        finally:
            slots.release()

    return await asyncio.to_thread(work)


@asynccontextmanager
async def lifespan(app):
    yield
    jobs.stop()


app = FastAPI(title="VisionTrack AI", version="1.0.0", lifespan=lifespan)
origin = os.getenv("FRONTEND_ORIGIN", "")
if origin:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Session"],
    )


@app.middleware("http")
async def guard(request: Request, call_next):
    start = time.monotonic()
    if request.url.path.startswith("/api/"):
        try:
            rate(request.client.host if request.client else "local")
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code)
    if request.method == "POST":
        try:
            length = int(request.headers["content-length"])
        except (KeyError, ValueError):
            return JSONResponse(
                {"detail": "A valid Content-Length is required"}, status_code=411
            )
        if length > 13 * 1024**2:
            return JSONResponse({"detail": "Request exceeds 13 MiB"}, status_code=413)
    res = await call_next(request)
    res.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path.startswith("/api/"):
        res.headers["Cache-Control"] = "no-store"
        logger.info(
            json.dumps(
                {
                    "route": request.url.path,
                    "status": res.status_code,
                    "elapsed_ms": round((time.monotonic() - start) * 1000),
                }
            )
        )
    return res


Size = Annotated[Literal[320, 480, 640], BeforeValidator(int)]
Score = Annotated[float, Query(ge=0.1, le=0.95)]
Overlap = Annotated[float, Query(ge=0.1, le=0.9)]
Line = Annotated[float, Query(ge=0.1, le=0.9)]


@app.get("/health")
def health():
    try:
        model = detector()
        return {"status": "ready", "provider": model.provider}
    except (OSError, RuntimeError, ValueError) as e:
        raise HTTPException(503, "Model initialization failed") from e


@app.get("/api/hardware")
def hardware():
    return {
        "providers": ort.get_available_providers(),
        "active": detector().provider,
        "cpu_percent": psutil.cpu_percent(),
        "ram_mib": round(psutil.Process().memory_info().rss / 1024**2, 1),
        **gpu_stats(),
    }


def defect_path():
    value = os.getenv("DEFECT_MODEL")
    return Path(value) if value and Path(value).is_file() else None


@app.get("/api/models")
def models():
    return {
        "general": {
            "name": "YOLO11n",
            "classes": list(detector().names.values()),
            "ready": True,
        },
        "defect": {"ready": bool(defect_path())},
        "training": bool(os.getenv("ADMIN_TOKEN"))
        and importlib.util.find_spec("ultralytics") is not None,
    }


@app.post("/api/detect/image")
async def image(
    file: UploadFile, size: Size = 640, confidence: Score = 0.35, iou: Overlap = 0.45
):
    raw = await read_upload(file)
    return await compute(
        lambda: detector().run(decode_image(raw), size, confidence, iou)
    )


@app.post("/api/detect/video")
async def video(
    file: UploadFile,
    session: str = Depends(owner),
    size: Size = 480,
    confidence: Score = 0.35,
    iou: Overlap = 0.45,
    stride: Annotated[int, Query(ge=1, le=30)] = 4,
    line: Line = 0.6,
):
    result = await compute(
        video_result, await read_upload(file), size, confidence, iou, stride, line
    )
    result["report_id"] = record(session, "traffic", result["summary"])
    return result


@app.post("/api/rtsp/{name}", dependencies=[Depends(admin)])
async def rtsp(name: str, session: str = Depends(owner), line: Line = 0.6):
    source = json.loads(os.getenv("RTSP_SOURCES", "{}")).get(name)
    if not source or not source.startswith(("rtsp://", "rtsps://")):
        raise HTTPException(404, "Unknown configured camera")
    calibration = json.loads(os.getenv("RTSP_CALIBRATION", "{}")).get(name)
    result = await compute(
        process_stream, source, 480, 0.35, 0.45, 4, line, True, calibration
    )
    result["report_id"] = record(session, "traffic", result["summary"])
    return result


@app.post("/api/inspect")
async def inspect(
    file: UploadFile, session: str = Depends(owner), confidence: Score = 0.35
):
    path = defect_path()
    if not path:
        raise HTTPException(409, "A trained defect ONNX model has not been configured")
    raw = await read_upload(file)
    out = await compute(
        lambda: detector(path).run(decode_image(raw), 640, confidence, 0.45)
    )
    out["verdict"] = "defective" if out["detections"] else "no defect detected"
    out["report_id"] = record(
        session,
        "inspection",
        {"verdict": out["verdict"], "detections": out["detections"]},
    )
    return out


@app.get("/api/reports")
def history(session: str = Depends(owner)):
    return reports(session)


@app.get("/api/analytics")
def analytics(session: str = Depends(owner)):
    rows = reports(session)
    inspections = [r["summary"] for r in rows if r["kind"] == "inspection"]
    return {
        "traffic": [r for r in rows if r["kind"] == "traffic"],
        "inspected": len(inspections),
        "defect_percent": round(
            100
            * sum(r["verdict"] == "defective" for r in inspections)
            / len(inspections),
            2,
        )
        if inspections
        else None,
    }


@app.get("/api/datasets", dependencies=[Depends(admin)])
def datasets():

    return [
        {
            "id": p.name,
            "classes": yaml.safe_load((p / "data.yaml").read_text())["names"],
        }
        for p in sorted((DATA / "datasets").glob("*"))
        if (p / "data.yaml").is_file() and len(p.name) == 32
    ]


@app.get("/api/models/versions", dependencies=[Depends(admin)])
def versions():
    return [
        {
            "version": p.parent.parent.name,
            "checkpoint": "best.pt",
            "modified": p.stat().st_mtime,
        }
        for p in sorted(
            (DATA / "runs").glob("*/weights/best.pt"),
            key=lambda k: k.stat().st_mtime,
            reverse=True,
        )
        if len(p.parent.parent.name) == 32
    ]


@app.post("/api/datasets", dependencies=[Depends(admin)])
async def upload_dataset(file: UploadFile):
    key = uuid.uuid4().hex
    path = DATA / "datasets" / key
    try:
        counts = await asyncio.to_thread(
            validate_archive, await read_upload(file), path
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
        zipfile.BadZipFile,
        yaml.YAMLError,
        UnicodeError,
    ) as e:
        shutil.rmtree(path, ignore_errors=True)
        raise HTTPException(422, "Invalid YOLO dataset: " + str(e)[:160]) from e
    return {"id": key, "splits": counts}


class Train(BaseModel):
    dataset: str = Field(pattern="^[0-9a-f]{32}$")
    epochs: int = Field(30, ge=1, le=300)
    imgsz: Size = 480
    batch: int = Field(4, ge=1, le=16)
    lr: float = Field(0.001, ge=0.000001, le=0.1)


@app.post("/api/training/start", dependencies=[Depends(admin)])
def train(config: Train):
    if (
        not importlib.util.find_spec("ultralytics")
        or not (ROOT / "models/yolo11n.pt").is_file()
    ):
        raise HTTPException(
            503, "Install training dependencies and prepare base weights"
        )
    path = DATA / "datasets" / config.dataset / "data.yaml"
    if not path.is_file():
        raise HTTPException(404, "Unknown dataset")
    return jobs.start(path, config.model_dump(exclude={"dataset"}))


@app.get("/api/training/status", dependencies=[Depends(admin)])
def status():
    return jobs.status()


@app.delete("/api/training/current", dependencies=[Depends(admin)])
def cancel():
    return jobs.stop()


class Export(BaseModel):
    version: str = Field(pattern="^[0-9a-f]{32}$")
    half: bool = False


@app.post("/api/models/export", dependencies=[Depends(admin)])
async def export(spec: Export):
    path = DATA / "runs" / spec.version / "weights/best.pt"
    if not path.is_file():
        raise HTTPException(404, "Checkpoint unavailable")

    def convert():
        from ultralytics import YOLO
        import torch

        if spec.half and not torch.cuda.is_available():
            raise HTTPException(422, "FP16 export requires CUDA")
        return YOLO(path).export(
            format="onnx",
            dynamic=not spec.half,
            half=spec.half,
            device=0 if spec.half else "cpu",
            simplify=False,
            opset=17,
        )

    result = await compute(convert)
    return FileResponse(result, filename=spec.version + ".onnx")


class Bench(BaseModel):
    size: Size = 480
    repeats: int = Field(10, ge=3, le=30)


@app.post("/api/benchmark", dependencies=[Depends(admin)])
async def bench(config: Bench):
    return await compute(benchmark, config.size, config.repeats)


@app.websocket("/ws/detection")
async def stream(
    ws: WebSocket,
    size: Size = 480,
    confidence: Score = 0.35,
    iou: Overlap = 0.45,
    line: Line = 0.6,
):
    await ws.accept()
    tracker = TrafficSession(line=line, threshold=confidence)
    try:
        for _ in range(900):
            raw = await asyncio.wait_for(ws.receive_bytes(), timeout=20)
            rate(ws.client.host if ws.client else "socket")
            if len(raw) > 1024**2:
                raise HTTPException(413, "Frame too large")
            pred = await compute(
                lambda: detector().run(decode_image(raw), size, 0.1, iou)
            )
            pred["detections"] = tracker.update(
                pred["detections"], pred["width"], pred["height"]
            )
            await ws.send_json({**pred, "summary": tracker.summary()})
        await ws.close(1000)
    except WebSocketDisconnect:
        return
    except (HTTPException, TimeoutError, KeyError):
        await ws.close(1008)


@app.websocket("/ws/training")
async def training_stream(ws: WebSocket):
    await ws.accept()
    try:
        admin("Bearer " + await asyncio.wait_for(ws.receive_text(), 5))
        while True:
            await ws.send_json(jobs.status())
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        return
    except (HTTPException, TimeoutError, KeyError):
        await ws.close(1008)


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
