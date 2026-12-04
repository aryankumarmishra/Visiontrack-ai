"""Small stateless FastAPI deployment for hosts that support request/response functions."""

import asyncio
import io
import time
from collections import deque
from typing import Literal, Annotated
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BeforeValidator
from PIL import Image, ImageOps, UnidentifiedImageError
from inference.engine import detector

app = FastAPI(title="VisionTrack AI · Public CPU API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Session"],
)
limit = asyncio.Semaphore(1)
starts = deque()


@app.get("/health")
def health():
    return {"status": "ready", "provider": detector().provider, "mode": "image-only"}


@app.get("/api/models")
def models():
    return {
        "general": {
            "name": "YOLO11n",
            "ready": True,
            "classes": list(detector().names.values()),
        },
        "defect": {"ready": False},
        "training": False,
    }


@app.get("/api/hardware")
def hardware():
    return {"active": detector().provider, "providers": [detector().provider]}


@app.post("/api/detect/image")
async def image(
    request: Request,
    file: UploadFile,
    size: Annotated[Literal[320, 480, 640], BeforeValidator(int)] = 480,
    confidence: float = Query(0.35, ge=0.1, le=0.95),
    iou: float = Query(0.45, ge=0.1, le=0.9),
):
    while starts and starts[0] < time.monotonic() - 60:
        starts.popleft()
    if limit.locked() or len(starts) >= 30:
        raise HTTPException(429, "Worker busy or rate limit reached")
    starts.append(time.monotonic())
    async with limit:
        try:
            raw = await file.read(3 * 1024**2 + 1)
            if len(raw) > 3 * 1024**2:
                raise HTTPException(413, "Maximum image size is 3 MiB")

            def run():
                with Image.open(io.BytesIO(raw)) as im:
                    if (
                        im.format not in ("JPEG", "PNG", "WEBP")
                        or im.width * im.height > 8_000_000
                    ):
                        raise HTTPException(422, "Unsupported image")
                    bgr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[
                        :, :, ::-1
                    ]
                    return detector().run(bgr, size, confidence, iou)

            return await asyncio.to_thread(run)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
            raise HTTPException(422, "Invalid image") from e
        finally:
            await file.close()
