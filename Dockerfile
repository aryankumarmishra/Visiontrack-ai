FROM node:22-bookworm-slim AS web
WORKDIR /source
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 DATA_DIR=/data MPLCONFIGDIR=/tmp/mpl ORT_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY inference inference
COPY tracking tracking
COPY benchmarks benchmarks
COPY training training
COPY models/yolo11n.onnx models/yolo11n.onnx
COPY frontend/public/intersection.jpg frontend/public/classes.json frontend/public/
COPY --from=web /source/dist frontend/dist
RUN useradd --uid 1000 --create-home vision && mkdir -p /data && chown vision /data && chmod -R a+rX /app
USER vision
EXPOSE 7860
CMD ["sh","-c","exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --ws-max-size 1048576 --limit-concurrency 32"]
