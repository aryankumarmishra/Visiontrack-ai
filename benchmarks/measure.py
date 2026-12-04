"""Compare identical preprocessed frames with explicit warm-up and synchronization."""

import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from inference.engine import Detector, MODEL, ROOT, THREADS, prepare, decode


def gpu_stats():
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
        ).splitlines()[0]
        util, memory = map(float, line.split(","))
        return {"gpu_percent": util, "vram_mib": memory}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def measure(run, blob, postprocess, image, size, repeats):
    for _ in range(3):
        run(blob)
    process = psutil.Process()
    process.cpu_percent()
    latencies, overall = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        tensor, geometry = prepare(image, size)
        begin = time.perf_counter()
        prediction = run(tensor)
        end = time.perf_counter()
        postprocess(prediction, geometry)
        latencies.append((end - begin) * 1000)
        overall.append((time.perf_counter() - start) * 1000)
    return {
        "fps": round(1000 / np.mean(overall), 2),
        "inference_ms": round(float(np.mean(latencies)), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "end_to_end_ms": round(float(np.mean(overall)), 2),
        "process_cpu_percent": process.cpu_percent(),
        "rss_mib": round(process.memory_info().rss / 1024**2, 1),
        "samples_ms": [round(x, 2) for x in latencies],
        **gpu_stats(),
    }


def benchmark(size=640, repeats=20, include_torch=True):
    image = cv2.imread(str(ROOT / "frontend/public/intersection.jpg"))
    blob, _ = prepare(image, size)
    rows, skipped = [], {}
    labels = json.loads((ROOT / "frontend/public/classes.json").read_text())

    def post(pred, geometry):
        return decode(pred, geometry, image.shape, labels, 0.35, 0.45)

    for provider in [
        "CPUExecutionProvider",
        "CUDAExecutionProvider",
        "TensorrtExecutionProvider",
    ]:
        if provider not in ort.get_available_providers():
            skipped[provider] = "Runtime provider unavailable"
            continue
        try:
            det = Detector(provider=provider)

            def run(tensor):
                return det.session.run(None, {det.input_name: tensor})[0]

            rows.append(
                {
                    "engine": "ONNX " + provider.replace("ExecutionProvider", ""),
                    "model_mib": round(MODEL.stat().st_size / 1024**2, 2),
                    **measure(run, blob, post, image, size, repeats),
                }
            )
            del det
        except RuntimeError as exc:
            skipped[provider] = str(exc)
    if include_torch:
        try:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(THREADS)
            for device in ("cpu", "cuda"):
                if device == "cuda" and not torch.cuda.is_available():
                    skipped["PyTorch CUDA"] = "CUDA device unavailable"
                    continue
                weights = ROOT / "models/yolo11n.pt"
                net = YOLO(weights).model.eval().to(device).fuse(verbose=False)

                @torch.inference_mode()
                def run(tensor):
                    return (
                        net(torch.from_numpy(tensor).to(device))[0]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                rows.append(
                    {
                        "engine": "PyTorch " + device.upper(),
                        "model_mib": round(weights.stat().st_size / 1024**2, 2),
                        **measure(run, blob, post, image, size, repeats),
                    }
                )
        except (ImportError, FileNotFoundError) as exc:
            skipped["PyTorch"] = type(exc).__name__
    return {
        "size": size,
        "repeats": repeats,
        "warmup": 3,
        "threads": THREADS,
        "precision": "FP32",
        "machine": platform.machine(),
        "input": "intersection.jpg",
        "rows": rows,
        "skipped": skipped,
        "timestamp": time.time(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "frontend/public/benchmark.json"
    )
    a = parser.parse_args()
    a.output.write_text(json.dumps(benchmark(a.size, a.repeats), indent=2) + "\n")
