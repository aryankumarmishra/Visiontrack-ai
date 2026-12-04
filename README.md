# VisionTrack AI

VisionTrack AI is a computer vision workspace for running YOLO11n, inspecting the predictions, tracking objects through video, and measuring the cost of inference. Open Detection studio and run the reference scene, upload an image or video, or activate a webcam. The sample overlay comes from a real CPU inference run. **Run detection** executes the model again on your device.

[Open VisionTrack AI](https://rawcdn.githack.com/aryankumarmishra/Visiontrack-ai/254c824fb6bb86c952deda8767df94cb0d9beb6d/index.html) · [Download source](https://github.com/aryankumarmishra/Visiontrack-ai/archive/refs/heads/main.zip) · [Model release](https://github.com/aryankumarmishra/Visiontrack-ai/releases/tag/model-v1)

The Git-backed demo runs inference in the browser. At the rawgit.hack external-content notice, choose **Open the page**. An additional [here.now deployment](https://azure-guitar-ej76.here.now/) serves the dynamic browser model and connects to the [temporary CPU API](https://spry-krypton-j8pdp09.tmp.now/docs). The here.now deployment expires on 5 December 2026 at 07:23 UTC and the API expires on 4 December at 08:18 UTC unless claimed.

![VisionTrack dashboard with real YOLO boxes on a Times Square traffic frame](docs/screenshots/overview.png)

## Capabilities

| Workspace | What runs |
|---|---|
| Overview and Detection studio | YOLO11n image, video and webcam inference, label filtering, thresholds, IDs, trails, JSON export and a fullscreen monitor. Browser mode keeps submitted media on-device. |
| Traffic intelligence | Vehicle-category counts, vehicles per sampled frame, directional crossings, per-stream identities, and local session history. The full backend uses ByteTrack. The browser uses IoU association. |
| Defect inspection | A trusted custom ONNX graph localizes defects and creates session-scoped inspection reports. The page displays the model availability before accepting submissions. |
| Model training | ZIP validation, guarded job launch and cancellation, train/validation/test partitions, transfer learning, checkpoints, learning curves, version lookup and ONNX export. |
| Performance lab | Measured browser runs and server comparisons. Shows throughput, latency percentiles, resource counters and downloadable results. |
| Architecture and Documentation | Interactive pipeline walkthrough, backend connection settings, API, local setup and training guides. |

## Engineering design

```mermaid
flowchart LR
    I[Camera, video or image] --> F[Frame preparation]
    F --> M[YOLO11n · ONNX Runtime]
    M --> T[ByteTrack session]
    T --> A[Traffic analytics]
    A --> API[FastAPI / WebSocket]
    API --> D[React console]
    I --> W[Browser WASM detector]
    W --> D
    A --> DB[(SQLite reports)]
```

A browser-only path makes a static deployment practical on a free host. A separate Python path uses OpenCV, ONNX Runtime and stream-scoped ByteTrack. It can run beside the camera or on a CUDA host. The dashboard sends media to a server only when the user selects server inference. The HTTP service bounds compute concurrency, image dimensions, bytes and video duration. Socket clients submit one frame at a time to control latency when capture outpaces inference.

The frontend uses React, TypeScript, Tailwind CSS, Framer Motion, Recharts and Lucide. The training and evaluation tools use PyTorch and Ultralytics. SQLite keeps report metadata separate from raw media. Exports and releases keep binary model weights outside Git.

## Actual performance

| CPU engine | End-to-end FPS | Mean inference | P95 inference |
|---|---:|---:|---:|
| ONNX Runtime | 14.57 | 64.81 ms | 84.66 ms |
| PyTorch | 10.96 | 88.60 ms | 100.99 ms |

These figures come from one 640 × 640 reference input, two execution threads, three warm-ups and twenty measured passes per engine. Consumer GPU performance, track identity accuracy and manufacturing inspection accuracy require separate validation. [Benchmark report](benchmarks/REPORT.md) · [Raw samples](frontend/public/benchmark.json)

## Run it

```sh
git clone https://github.com/aryankumarmishra/Visiontrack-ai.git
cd Visiontrack-ai
python scripts/fetch_model.py
docker compose up --build
```

Open http://localhost:7860 for the dashboard and http://localhost:7860/docs for the interactive API. For a Python install, RTX 4060 configuration, GPU-cloud connection or host-specific rollout, see the deployment guide. [Deployment and GPU setup](docs/DEPLOYMENT.md)

```sh
curl -fsS http://localhost:7860/health
curl -fsS -F file=@frontend/public/intersection.jpg 'http://localhost:7860/api/detect/image?size=640&confidence=0.35&iou=0.45'
```

For a bounded video, credentials for report isolation are an opaque random session ID supplied as X-Session. Record the value if you want the same client to retrieve its report later.

```sh
SESSION_ID=$(python -c 'import secrets; print(secrets.token_hex(24))')
curl -fsS -H "X-Session: $SESSION_ID" -F file=@clip.mp4 'http://localhost:7860/api/detect/video?stride=4&line=0.6'
curl -fsS -H "X-Session: $SESSION_ID" http://localhost:7860/api/analytics
```

## Training and evaluation

The sample contains 40 generated surface images with YOLO scratch/crack labels. The validator checks directory structure, image dimensions, class indices, normalized box geometry and duplicate images. Training starts from the official YOLO11n checkpoint, logs per-epoch metrics and stores each run in a separate directory. A two-epoch smoke test demonstrated the full pipeline. It yielded low precision, and the public demo leaves industrial defect inspection unconfigured. [Training guide](docs/TRAINING.md) · [Synthetic test results](benchmarks/synthetic-test.json)

## Verification

```sh
pip install -r requirements.txt -r tests/requirements.txt
python scripts/fetch_model.py
python -m pytest -q
npm ci --prefix frontend
npm run build --prefix frontend
```

Automated checks cover letterboxing, class-aware NMS, real image inference, observed track IDs and crossings, calibration, bounded video, WebSocket replies, private report isolation, dataset validation and protected endpoints. The GitHub workflow builds the multi-stage Docker image and exercises the image API in a running container.

## Deployment scope and limitations

- The accountless here.now demo has a 24-hour retention window unless claimed by its owner. Its browser detector remains independent of the optional remote CPU API.
- The temporary Vercel CPU service handles still images. The full Docker backend provides WebSockets, video jobs, RTSP capture, training and persistent reports. Operator features require a private backend token.
- The general detector has 80 COCO labels. The sample street photograph and synthetic training set have separate licenses. Public speed estimates require camera calibration. Frame skipping and occlusion can produce missed crossings or identity switches.
- Future evaluation should cover real labeled industrial defects, annotated traffic videos and repeated RTX 4060 benchmarks. A shared scheduler and authenticated persistent database would be the next steps for a multi-tenant deployment.

[Licenses and attribution](docs/LICENSES.md) · [Interview guide](INTERVIEW_GUIDE.md) · [Resume bullets](docs/RESUME.md)
