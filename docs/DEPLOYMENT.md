# Running and deploying VisionTrack AI

## CPU server and dashboard

Use Python 3.12 and Node 22 or later. From the repository root on Linux or macOS, run the following commands. On Windows, activate the virtual environment with its Scripts directory.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_model.py
npm ci --prefix frontend
npm run build --prefix frontend
uvicorn backend.app:app --host 127.0.0.1 --port 7860 --workers 1 --ws-max-size 1048576
```

Open http://localhost:7860 for the console and http://localhost:7860/docs for OpenAPI. The general model warms up when first loaded. The browser downloads its model and WebAssembly runtime on first use. Camera access requires HTTPS or localhost. Give camera permission only when activating a source.

For Docker, prepare both model copies with the fetch script, then run the following command. The multi-stage build compiles the frontend and installs the CPU runtime. The container serves the UI on the same origin and retains summarized reports in a named volume.

```sh
python scripts/fetch_model.py
docker compose up --build -d
curl -fsS http://localhost:7860/health
```

## RTX 4060 or an NVIDIA cloud VM

Install an NVIDIA driver and choose CUDA and cuDNN versions supported by the pinned runtime. Use the official PyTorch installer for the matching CUDA build. For example, on a machine compatible with the CUDA 12.6 PyTorch build, use a clean Python 3.12 environment.

```sh
pip install -r requirements.txt
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.22.1
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r training/requirements.txt
python scripts/export_base.py
python -c "import torch,onnxruntime as ort; print(torch.cuda.is_available(), ort.get_available_providers())"
npm ci --prefix frontend
npm run build --prefix frontend
uvicorn backend.app:app --host 127.0.0.1 --port 7860 --workers 1 --ws-max-size 1048576
```

Open the local UI and select the FastAPI model in Detection studio. Verify the actual provider with /health and check GPU activity during inference using nvidia-smi. The browser runs its own WASM CPU engine until FastAPI is selected. Start with 480-pixel inputs, a training batch of 4, and one worker. Reduce input size, batch size, or sampling frequency if memory is tight. Frame queues hold one in-flight frame per client.

On a remote VM, terminate HTTPS at a reverse proxy and enable WebSocket upgrades. Keep RTSP cameras on a private network. Set FRONTEND_ORIGIN to the exact site origin for cross-origin use. In Documentation, enter the reachable HTTPS endpoint and test the connection. A remote browser's localhost refers to that browser's own machine. The same-origin local UI is the simplest path for an RTX laptop. The project has CPU measurements only.

For optional TensorRT inference, install a compatible TensorRT runtime and an ONNX Runtime build exposing TensorrtExecutionProvider. Set ORT_PROVIDER=TensorrtExecutionProvider, warm the model and confirm /health. The benchmark checks available providers and records skips. Half-precision ONNX export accepts an export request with half=true on a CUDA machine. Use the matching input resolution for fixed-shape exports.

[ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) · [PyTorch installation](https://pytorch.org/get-started/locally/) · [TensorRT provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

## Free public hosting

The verified Git-backed demo is available at https://rawcdn.githack.com/aryankumarmishra/Visiontrack-ai/254c824fb6bb86c952deda8767df94cb0d9beb6d/index.html. Choose **Open the page** at the external-content notice. The CDN serves the compiled application from the demo branch.

The browser edition can be served by a static host. Install frontend dependencies, fetch the model and build. Publish **frontend/dist**. The standard build serves the dynamic graph and WASM files from the same origin. Set VITE_API_URL at build time to a full backend or choose one under Documentation. Leaving it empty keeps browser inference usable independently.

The Git-backed CDN edition uses the demo branch and a revision-pinned, checksum-verified public graph. Run scripts/build_cdn.sh with an empty destination directory to generate it. This edition uses 640 × 640 browser input. Source and model binaries live separately. A production githack URL includes the exact published commit. GitHub Pages support is an optional manually triggered workflow.

A full CPU deployment fits a Docker-compatible host such as Hugging Face Spaces with CPU Basic selected. In a signed-in account, create a Docker Space, set app_port to 7860 in its README metadata, upload the repository plus the verified ONNX files as deployment assets, then build. Use writable temporary storage or mount a volume at DATA_DIR. Ephemeral storage can discard report history on restart. Do not configure paid GPU hardware for the CPU demo.

The smaller Vercel Python profile serves /health, /api/models, /api/hardware and /api/detect/image. Copy scripts/serverless/{api,requirements.txt,vercel.json}, inference/ and models/yolo11n.onnx into an isolated deployment directory. With the current Vercel CLI, run `vercel deploy --temporary -y` for an accountless preview. A temporary deployment has a server-set expiry and can be kept via its private claim link. For a user-owned project, deploy that directory from a signed-in Hobby account. Browser video and webcam modes process locally. Training, RTSP, persistent reports and WebSockets use the full server.

## Security and resource controls

- Set ADMIN_TOKEN to a random secret in the backend environment to enable privileged calls. Training also requires PyTorch, Ultralytics and the trusted base checkpoint. Operator tokens entered in the UI stay in memory.
- Keep deployment secrets and camera credentials outside Git. RTSP_SOURCES maps an operator-defined name to a complete rtsp:// or rtsps:// URL. Clients submit a name. The capture endpoint requires the operator token.
- The full HTTP service accepts videos up to 12 MiB, 20 seconds and 1080p, samples up to 90 frames, and admits one inference operation at a time. It limits request frequency and returns 429 when saturated. The public serverless profile accepts images up to 3 MiB with per-instance limits. Add shared quotas and authentication before a large multi-user deployment.
- Run one Uvicorn worker per model instance. Set proxy request and WebSocket frame limits, especially when exposing multipart uploads. Disable proxy logging of Authorization and camera URLs.
- Raw media is decoded in memory or a temporary file. Saved reports contain summaries and detection metadata and are isolated by a random session identifier. Keep the session identifier private. SQLite report cleanup runs on subsequent writes with a seven-day cutoff.
- Set RTSP_CALIBRATION to a JSON object keyed by camera name. Each camera entry has four non-collinear normalized image points in image and four corresponding ground-plane coordinates in meters. Use measured landmarks visible on the road plane. The server estimates speed from the bottom-center of vehicle tracks. Validate against independent measurements before deployment.
