import { fixedSize } from "./model";
import { useEffect, useRef, useState } from "react";
import {
  Camera,
  Download,
  FileVideo,
  Focus,
  Play,
  ScanLine,
  SlidersHorizontal,
  Square,
  Upload,
} from "lucide-react";
import { Monitor, PageTitle, PanelTitle, Classes, Meta, useAsset } from "./ui";
import {
  api,
  download,
  empty,
  errorText,
  form,
  type Frame,
  type Summary,
  asset,
} from "./types";
import type { BrowserTracker } from "./browser";
type Props = {
  traffic?: boolean;
  backend: string;
  connected: boolean;
  imageOnly?: boolean;
};
export default function Studio({
  traffic = false,
  backend,
  connected,
  imageOnly,
}: Props) {
  const ref = useAsset<Frame>("reference.json");
  const [frame, show] = useState<Frame | null>(null),
    [picture, setPicture] = useState(""),
    [busy, setBusy] = useState(false),
    [message, say] = useState(""),
    [source, setSource] = useState("Reference scene");
  const [conf, setConf] = useState(0.35),
    [iou, setIou] = useState(0.45),
    [size, setSize] = useState(fixedSize || 480),
    [line, setLine] = useState(0.6),
    [stride, setStride] = useState(2),
    [tracking, track] = useState(true),
    [filter, setFilter] = useState("all"),
    [engine, select] = useState("browser");
  const [summary, sum] = useState<Summary>(empty),
    [history, hist] = useState<{ t: number; n: number }[]>([]),
    [fps, setFps] = useState<number | null>(null);
  const token = useRef(0),
    live = useRef<MediaStream | null>(null),
    media = useRef<HTMLVideoElement | null>(null),
    socket = useRef<WebSocket | null>(null),
    picker = useRef<HTMLInputElement>(null),
    tracker = useRef<BrowserTracker | null>(null);
  const batch = useRef<
      { time: number; detections: Frame["detections"]; inference_ms: number }[]
    >([]),
    urls = useRef<string[]>([]);
  const [saved, setSaved] = useState<{ at: string; summary: Summary }[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("vt-traffic") || "[]");
    } catch {
      return [];
    }
  });
  function stop() {
    token.current++;
    live.current?.getTracks().forEach((t) => t.stop());
    live.current = null;
    media.current?.pause();
    media.current = null;
    if (socket.current) {
      socket.current.close();
      socket.current = null;
    }
    urls.current.forEach(URL.revokeObjectURL);
    urls.current = [];
  }
  useEffect(
    () => () => {
      stop();
    },
    [],
  );
  function reset() {
    stop();
    setBusy(true);
    say("");
    hist([]);
    setFps(null);
    sum(empty);
    show(null);
    setPicture("");
    batch.current = [];
    return token.current;
  }
  async function sample() {
    const key = reset();
    setSource("Reference scene");
    try {
      const b = await import("./browser");
      await analyze(await b.sampleCanvas(), key, false);
    } catch (e) {
      if (key === token.current) say(errorText(e));
    } finally {
      if (key === token.current) setBusy(false);
    }
  }
  async function analyze(c: HTMLCanvasElement, key: number, sequence: boolean) {
    const began = performance.now();
    let result: Frame;
    let serverSummary: Summary | undefined;
    if (engine === "server") {
      const blob = await new Promise<Blob>((resolve, reject) =>
        c.toBlob(
          (b) => (b ? resolve(b) : reject(Error("Frame encoding failed"))),
          "image/jpeg",
          0.85,
        ),
      );
      if (sequence && tracking && !imageOnly) {
        const ws = socket.current;
        if (!ws || ws.readyState !== WebSocket.OPEN)
          throw Error("Stream disconnected. Start the source again.");
        const reply = await new Promise<Frame & { summary: Summary }>(
          (resolve, reject) => {
            const timer = setTimeout(
              () => reject(Error("Frame timed out")),
              15000,
            );
            ws.onmessage = (e) => {
              clearTimeout(timer);
              resolve(JSON.parse(e.data));
            };
            ws.onclose = () => {
              clearTimeout(timer);
              reject(Error("Stream closed"));
            };
            ws.send(blob);
          },
        );
        result = reply;
        serverSummary = reply.summary;
      } else {
        result = await (
          await api(
            backend,
            "/api/detect/image?size=" +
              size +
              "&confidence=" +
              conf +
              "&iou=" +
              iou,
            { method: "POST", body: form(blob) },
          )
        ).json();
      }
    } else {
      const b = await import("./browser");
      result = await b.infer(c, size, conf, iou);
      if (sequence && tracking) {
        result.detections = tracker.current!.update(result.detections, line);
        serverSummary = structuredClone(tracker.current!.summary);
      }
    }
    if (key !== token.current) return;
    if (engine === "server" && imageOnly && sequence && tracking) {
      result.detections = tracker.current!.update(result.detections, line);
      serverSummary = structuredClone(tracker.current!.summary);
    }
    if (serverSummary) sum(serverSummary);
    setPicture(c.toDataURL("image/jpeg", 0.85));
    show(result);
    setFps(1000 / (performance.now() - began));
    hist((prev) => [
      ...prev.slice(-59),
      {
        t: performance.now(),
        n: result.detections.filter((d) =>
          ["car", "bus", "truck", "motorcycle"].includes(d.label),
        ).length,
      },
    ]);
    batch.current.push({
      time: media.current?.currentTime || 0,
      detections: result.detections,
      inference_ms: result.inference_ms,
    });
    if (batch.current.length > 900) batch.current.shift();
  }
  async function videoLoop(
    video: HTMLVideoElement,
    key: number,
    camera: boolean,
  ) {
    const b = await import("./browser");
    tracker.current = new b.BrowserTracker();
    if (engine === "server" && tracking && !imageOnly) {
      const u = new URL(backend || location.origin);
      u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
      u.pathname = "/ws/detection";
      u.search = new URLSearchParams({
        size: String(size),
        confidence: String(conf),
        iou: String(iou),
        line: String(line),
      }).toString();
      const ws = new WebSocket(u);
      socket.current = ws;
      await new Promise<void>((r, j) => {
        ws.onopen = () => r();
        ws.onerror = () => j(Error("WebSocket connection failed"));
      });
    }
    if (key !== token.current) return;
    const c = document.createElement("canvas"),
      ratio = Math.min(1, 960 / video.videoWidth);
    c.width = Math.max(1, Math.round(video.videoWidth * ratio));
    c.height = Math.max(1, Math.round(video.videoHeight * ratio));
    let samples = 0;
    if (camera) await video.play();
    while (key === token.current && samples < 900) {
      if (!camera) {
        const target = (samples * stride) / 15;
        if (target >= video.duration) break;
        if (target !== video.currentTime)
          await new Promise<void>((r, j) => {
            video.onseeked = () => r();
            video.onerror = () => j(Error("Cannot seek this video"));
            video.currentTime = target;
          });
      }
      if (key !== token.current) break;
      c.getContext("2d")!.drawImage(video, 0, 0, c.width, c.height);
      await analyze(c, key, true);
      samples++;
      if (camera)
        await new Promise((r) =>
          setTimeout(r, engine === "server" ? 550 : 25 * stride),
        );
    }
  }
  async function fileInput(file: File) {
    const key = reset();
    setSource(file.name);
    try {
      if (file.size > 12 * 1024 * 1024)
        throw Error("Choose a file under 12 MiB.");
      const u = URL.createObjectURL(file);
      urls.current.push(u);
      if (file.type.startsWith("video/")) {
        const v = document.createElement("video");
        v.muted = true;
        v.playsInline = true;
        media.current = v;
        await new Promise<void>((r, j) => {
          v.onloadeddata = () => r();
          v.onerror = () => j(Error("Unsupported video codec"));
          v.src = u;
        });
        if (
          !Number.isFinite(v.duration) ||
          v.duration > 20 ||
          v.videoWidth * v.videoHeight > 1920 * 1080
        )
          throw Error("Use a clip up to 20 seconds and 1080p.");
        await videoLoop(v, key, false);
      } else {
        const img = new Image();
        img.src = u;
        await img.decode();
        if (img.width * img.height > 12000000)
          throw Error("Image exceeds 12 megapixels.");
        const c = document.createElement("canvas");
        c.width = img.width;
        c.height = img.height;
        c.getContext("2d")!.drawImage(img, 0, 0);
        await analyze(c, key, false);
      }
    } catch (e) {
      if (key === token.current) say(errorText(e));
    } finally {
      if (key === token.current) {
        stop();
        setBusy(false);
      }
    }
  }
  async function camera() {
    const key = reset();
    setSource("Webcam");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      if (key !== token.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      live.current = stream;
      const v = document.createElement("video");
      v.autoplay = true;
      v.muted = true;
      v.playsInline = true;
      media.current = v;
      await new Promise<void>((r, j) => {
        v.onloadeddata = () => r();
        v.onerror = () => j(Error("Camera unavailable"));
        v.srcObject = stream;
      });
      await videoLoop(v, key, true);
    } catch (e) {
      if (key === token.current) say(errorText(e));
    } finally {
      if (key === token.current) {
        stop();
        setBusy(false);
      }
    }
  }
  const current = frame || ref,
    visible = current
      ? {
          ...current,
          detections: current.detections.filter(
            (d) =>
              (filter === "all" || d.label === filter) &&
              (!traffic ||
                ["car", "motorcycle", "bus", "truck"].includes(d.label)),
          ),
        }
      : null;
  function save() {
    const rows = [{ at: new Date().toISOString(), summary }, ...saved].slice(
      0,
      20,
    );
    setSaved(rows);
    localStorage.setItem("vt-traffic", JSON.stringify(rows));
  }
  return (
    <>
      <PageTitle
        label={traffic ? "ANALYTICS" : "WORKSPACE"}
        title={traffic ? "Traffic intelligence" : "Detection studio"}
        sub={
          traffic
            ? "Measure vehicle presence, trajectories, and directional crossings."
            : "Run YOLO on a sample, uploaded media, or a camera feed."
        }
      />
      <div className="workspace-grid">
        <div>
          <section className="panel feed">
            <PanelTitle
              icon={<ScanLine />}
              title={traffic ? "Traffic monitor" : "Detection monitor"}
              right={
                <span className="pill">
                  <i />
                  {busy ? "Processing" : "Ready"}
                </span>
              }
            />
            <Monitor
              frame={visible}
              label={frame ? source : "REFERENCE FRAME"}
              line={traffic ? line : undefined}
            >
              {picture ? (
                <img src={picture} alt="Current analyzed frame" />
              ) : undefined}
            </Monitor>
            <div className="command-bar">
              <button className="btn primary" disabled={busy} onClick={sample}>
                <Play size={15} />
                Run sample
              </button>
              <button
                className="btn secondary"
                disabled={busy}
                onClick={() => picker.current?.click()}
              >
                <Upload size={15} />
                Upload
              </button>
              <button
                className="btn secondary"
                disabled={busy}
                onClick={camera}
              >
                <Camera size={15} />
                Webcam
              </button>
              {busy && (
                <button
                  className="btn secondary"
                  onClick={() => {
                    stop();
                    setBusy(false);
                  }}
                >
                  <Square size={14} />
                  Stop
                </button>
              )}
            </div>
            <input
              ref={picker}
              type="file"
              hidden
              accept="image/jpeg,image/png,image/webp,video/mp4,video/webm"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) fileInput(f);
                e.target.value = "";
              }}
            />
            {message && (
              <p className="alert" role="alert">
                {message}
              </p>
            )}
            <p className="hint">
              {engine === "browser"
                ? "Media is processed on this device."
                : "Frames are sent to your selected FastAPI backend."}{" "}
              Video limit 20 s · 12 MiB.
            </p>
          </section>
          <section className="panel beneath">
            <PanelTitle
              icon={<Focus />}
              title={traffic ? "Traffic metrics" : "Frame output"}
              right={
                <button
                  className="text-btn"
                  disabled={!frame}
                  onClick={() =>
                    download(
                      { source, frames: batch.current, summary },
                      "visiontrack-detection.json",
                    )
                  }
                >
                  <Download size={14} /> Export
                </button>
              }
            />
            <div className="stats-inline">
              <div>
                <strong>{visible?.detections.length ?? "—"}</strong>
                <small>
                  {traffic ? "Vehicles in frame" : "Objects in frame"}
                </small>
              </div>
              <div>
                <strong>
                  {traffic
                    ? summary.crossings.up || 0
                    : current?.inference_ms.toFixed(1)}
                  {!traffic && <em> ms</em>}
                </strong>
                <small>
                  {traffic ? "Upward crossings" : "Inference latency"}
                </small>
              </div>
              <div>
                <strong>
                  {traffic
                    ? summary.crossings.down || 0
                    : fps?.toFixed(1) || "—"}
                </strong>
                <small>
                  {traffic ? "Downward crossings" : "Processing FPS"}
                </small>
              </div>
            </div>
            {traffic && (
              <>
                <Meta title="Unique tracked objects" value={summary.unique} />
                <div className="hint">
                  Vehicle density · vehicles per sampled frame
                </div>
                <div className="density">
                  {history.map((x, i) => (
                    <i
                      key={i}
                      title={x.n + " vehicles"}
                      style={{ height: Math.min(60, 3 + x.n * 6) }}
                    />
                  ))}
                </div>
                <button
                  className="btn secondary"
                  disabled={!summary.frames}
                  onClick={save}
                >
                  Save session
                </button>
              </>
            )}
          </section>
          {traffic && (
            <section className="panel beneath">
              <PanelTitle icon={<FileVideo />} title="Session history" />
              {saved.length ? (
                saved.map((r, i) => (
                  <Meta
                    key={i}
                    title={new Date(r.at).toLocaleString()}
                    value={r.summary.unique + " unique"}
                  />
                ))
              ) : (
                <p className="empty">Saved traffic sessions appear here.</p>
              )}
            </section>
          )}
        </div>
        <div className="side-panels">
          <section className="panel settings">
            <PanelTitle
              icon={<SlidersHorizontal />}
              title="Detection settings"
            />
            <fieldset disabled={busy}>
              <label>
                Model
                <select value={engine} onChange={(e) => select(e.target.value)}>
                  <option value="browser">YOLO11n · Browser CPU</option>
                  <option value="server" disabled={!connected}>
                    YOLO11n · FastAPI {connected ? "" : "(connect first)"}
                  </option>
                </select>
              </label>
              {[
                [conf, setConf, "Confidence threshold"],
                [iou, setIou, "IoU threshold"],
                ...(traffic ? [[line, setLine, "Counting line height"]] : []),
              ].map(([v, set, l]) => (
                <label key={String(l)}>
                  <span>
                    {String(l)}
                    <b>{Number(v).toFixed(2)}</b>
                  </span>
                  <input
                    type="range"
                    min=".1"
                    max=".9"
                    step=".05"
                    value={Number(v)}
                    onChange={(e) =>
                      (set as (v: number) => void)(+e.target.value)
                    }
                  />
                </label>
              ))}
              <label>
                Input resolution
                <select
                  value={engine === "browser" && fixedSize ? fixedSize : size}
                  disabled={engine === "browser" && !!fixedSize}
                  onChange={(e) => setSize(+e.target.value)}
                >
                  {[320, 480, 640].map((v) => (
                    <option key={v} value={v}>
                      {v} × {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Video sampling step
                <select
                  value={stride}
                  onChange={(e) => setStride(+e.target.value)}
                >
                  {[1, 2, 4, 8].map((v) => (
                    <option value={v} key={v}>
                      {v}/15 second
                    </option>
                  ))}
                </select>
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={tracking}
                  onChange={(e) => track(e.target.checked)}
                />
                Track objects
              </label>
              <p className="hint">
                {engine === "browser" || imageOnly
                  ? "Browser IoU association"
                  : "ByteTrack server association"}
              </p>
            </fieldset>
            <label>
              Visible category
              <select
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              >
                <option value="all">All classes</option>
                {[
                  ...new Set((current?.detections || []).map((d) => d.label)),
                ].map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
          </section>
          <Classes frame={visible} />
        </div>
      </div>
    </>
  );
}
