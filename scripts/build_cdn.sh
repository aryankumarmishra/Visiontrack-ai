#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?Pass an empty output directory outside the repository}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [ -n "$(ls -A "$out")" ]; then
  echo "Choose an empty output directory." >&2
  exit 2
fi
cd "$root/frontend"
export VITE_MODEL_URL=https://huggingface.co/aaurelions/yolo11n.onnx/resolve/f46d9b72aa9a0f02bc00484446e2310b1a549bce/yolo11n.onnx
export VITE_MODEL_SHA256=5ad2aa77f7f678c06880f024444cb02f5eb53f991b4a64c819805c6c701fc9b8
npm run build -- --outDir "$out"
# The remote fixed-shape graph is loaded and verified by the browser.
rm -f "$out/yolo11n.onnx"
