import { remoteModel, fixedSize, modelDigest } from "./model";
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url";
import moduleUrl from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import {
  asset,
  type Box,
  type Detection,
  type Frame,
  type Summary,
} from "./types";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = {
  wasm: new URL(wasmUrl, document.baseURI).href,
  mjs: new URL(moduleUrl, document.baseURI).href,
};
let loading: Promise<[ort.InferenceSession, string[]]> | undefined;
async function loadModel() {
  if (!remoteModel)
    return ort.InferenceSession.create(asset("yolo11n.onnx"), {
      executionProviders: ["wasm"],
    });
  const r = await fetch(remoteModel);
  if (!r.ok) throw Error("Model download failed (" + r.status + ")");
  const bytes = await r.arrayBuffer();
  const digest = Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (b) => b.toString(16).padStart(2, "0"),
  ).join("");
  if (digest !== modelDigest) throw Error("Model integrity check failed");
  return ort.InferenceSession.create(new Uint8Array(bytes), {
    executionProviders: ["wasm"],
  });
}
function engine() {
  if (!loading)
    loading = Promise.all([
      loadModel(),
      fetch(asset("classes.json")).then((r) => r.json()),
    ]).catch((e) => {
      loading = undefined;
      throw e;
    });
  return loading;
}
export function overlap(a: Box, b: Box) {
  const i =
    Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return (
    i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i || 1)
  );
}
export async function infer(
  source: HTMLCanvasElement,
  size: number,
  conf: number,
  iou: number,
): Promise<Frame> {
  size = fixedSize || size;
  const [session, names] = await engine();
  const start = performance.now();
  const w = source.width,
    h = source.height,
    ratio = Math.min(size / w, size / h);
  const rw = Math.round(w * ratio),
    rh = Math.round(h * ratio),
    left = Math.floor((size - rw) / 2),
    top = Math.floor((size - rh) / 2);
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(source, left, top, rw, rh);
  const pixels = ctx.getImageData(0, 0, size, size).data,
    n = size * size,
    input = new Float32Array(3 * n);
  for (let j = 0; j < n; j++) {
    input[j] = pixels[4 * j] / 255;
    input[n + j] = pixels[4 * j + 1] / 255;
    input[2 * n + j] = pixels[4 * j + 2] / 255;
  }
  const tensor = new ort.Tensor("float32", input, [1, 3, size, size]),
    t = performance.now();
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const ms = performance.now() - t;
  const head = out[session.outputNames[0]],
    v = head.data as Float32Array,
    count = head.dims[2],
    candidates: Detection[] = [];
  for (let j = 0; j < count; j++) {
    let id = 0,
      score = 0;
    for (let i = 0; i < names.length; i++) {
      const s = v[(4 + i) * count + j];
      if (s > score) {
        score = s;
        id = i;
      }
    }
    if (score < conf) continue;
    const x = v[j],
      y = v[count + j],
      bw = v[count * 2 + j],
      bh = v[count * 3 + j];
    const box = [
      (x - bw / 2 - left) / rw,
      (y - bh / 2 - top) / rh,
      (x + bw / 2 - left) / rw,
      (y + bh / 2 - top) / rh,
    ].map((a) => Math.max(0, Math.min(1, a))) as Box;
    if (box[2] > box[0] && box[3] > box[1])
      candidates.push({ label: names[id], class_id: id, score, box });
  }
  tensor.dispose();
  Object.values(out).forEach((o) => o.dispose());
  candidates.sort((a, b) => b.score - a.score);
  const detections: Detection[] = [];
  for (const d of candidates) {
    if (
      !detections.some(
        (b) => b.class_id === d.class_id && overlap(b.box, d.box) > iou,
      )
    )
      detections.push(d);
    if (detections.length >= 200) break;
  }
  return {
    width: w,
    height: h,
    detections,
    inference_ms: ms,
    processing_ms: performance.now() - start,
    provider: "WebAssembly CPU",
  };
}
export async function sampleCanvas() {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = asset("intersection.jpg");
  await img.decode();
  const c = document.createElement("canvas");
  c.width = img.width;
  c.height = img.height;
  c.getContext("2d")!.drawImage(img, 0, 0);
  return c;
}
type Track = {
  id: number;
  label: string;
  box: Box;
  side: number;
  last: number;
  trail: number[][];
};
export class BrowserTracker {
  tracks: Track[] = [];
  next = 1;
  summary: Summary = { unique: 0, by_class: {}, crossings: {}, frames: 0 };
  update(items: Detection[], line: number) {
    this.summary.frames++;
    const frame = this.summary.frames,
      used = new Set<number>();
    this.tracks = this.tracks.filter((t) => frame - t.last < 12);
    return items.map((d) => {
      let best: Track | undefined,
        score = 0.23;
      for (const t of this.tracks) {
        const v = overlap(t.box, d.box);
        if (t.label === d.label && !used.has(t.id) && v > score) {
          best = t;
          score = v;
        }
      }
      if (!best) {
        best = {
          id: this.next++,
          label: d.label,
          box: d.box,
          side: 0,
          last: frame,
          trail: [],
        };
        this.tracks.push(best);
        this.summary.unique++;
        this.summary.by_class[d.label] =
          (this.summary.by_class[d.label] || 0) + 1;
      }
      const x = (d.box[0] + d.box[2]) / 2,
        y = (d.box[1] + d.box[3]) / 2,
        side = y > line + 0.012 ? 1 : y < line - 0.012 ? -1 : 0;
      if (
        side &&
        best.side &&
        side !== best.side &&
        ["car", "truck", "bus", "motorcycle"].includes(d.label)
      ) {
        const dir = side > 0 ? "down" : "up";
        this.summary.crossings[dir] = (this.summary.crossings[dir] || 0) + 1;
      }
      if (side) best.side = side;
      best.last = frame;
      best.box = d.box;
      used.add(best.id);
      best.trail.push([x, y]);
      if (best.trail.length > 24) best.trail.shift();
      return { ...d, id: best.id, trail: [...best.trail] };
    });
  }
}
