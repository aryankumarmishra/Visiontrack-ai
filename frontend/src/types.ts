export type Box = [number, number, number, number];
export type Detection = {
  label: string;
  class_id: number;
  score: number;
  box: Box;
  id?: number;
  trail?: number[][];
};
export type Frame = {
  detections: Detection[];
  width: number;
  height: number;
  inference_ms: number;
  processing_ms: number;
  provider: string;
};
export type Summary = {
  unique: number;
  by_class: Record<string, number>;
  crossings: Record<string, number>;
  frames: number;
};
export type Row = {
  engine: string;
  fps: number;
  inference_ms: number;
  p50_ms: number;
  p95_ms: number;
  end_to_end_ms: number;
  rss_mib?: number;
  process_cpu_percent?: number;
  model_mib: number;
  samples_ms?: number[];
  gpu_percent?: number;
  vram_mib?: number;
};
export type Bench = {
  rows: Row[];
  size: number;
  repeats: number;
  threads: number;
  warmup: number;
  precision: string;
  skipped: Record<string, string>;
  timestamp: number;
};
export const empty: Summary = {
  unique: 0,
  by_class: {},
  crossings: {},
  frames: 0,
};
export const asset = (file: string) =>
  new URL(import.meta.env.BASE_URL + file, document.baseURI).href;
export const hues = ["#43e4de", "#ba9aff", "#ffbc68", "#82d79a", "#7bb7f8"];
export const color = (label: string) =>
  ({
    car: hues[0],
    bus: hues[1],
    truck: hues[2],
    person: hues[3],
    "traffic light": hues[3],
    motorcycle: hues[4],
  })[label] || hues[0];
export function download(data: unknown, name: string) {
  const u = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}
export function errorText(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}
const stored = localStorage.getItem("vt-session") || crypto.randomUUID();
localStorage.setItem("vt-session", stored);
export async function api(
  base: string,
  path: string,
  options: RequestInit = {},
  token = "",
) {
  const headers = new Headers(options.headers);
  headers.set("X-Session", stored);
  if (token) headers.set("Authorization", "Bearer " + token);
  const r = await fetch(base + path, {
    ...options,
    headers,
    signal: options.signal || AbortSignal.timeout(90000),
  });
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    throw Error(
      typeof j.detail === "string"
        ? j.detail
        : "Request failed (" + r.status + ")",
    );
  }
  return r;
}
export function form(file: Blob) {
  const data = new FormData();
  data.append("file", file, file instanceof File ? file.name : "frame.jpg");
  return data;
}
