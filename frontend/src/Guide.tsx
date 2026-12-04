import { useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  BookOpen,
  Camera,
  ChartColumn,
  CircuitBoard,
  Cpu,
  Download,
  Focus,
  GitBranch,
  Layers,
  PlugZap,
  Radio,
  ScanLine,
  Waypoints,
} from "lucide-react";
import { Link, PageTitle, PanelTitle, Meta } from "./ui";
import { asset, errorText } from "./types";
export function Architecture() {
  const nodes = [
    {
      icon: Camera,
      name: "Media input",
      sub: "Webcam, uploaded files, or an operator-configured RTSP camera.",
      detail:
        "The browser asks for camera permission when you activate the webcam. Local mode processes pixels on the device. A server session opens one named camera at a time.",
    },
    {
      icon: Layers,
      name: "Frame processing",
      sub: "Decode, resize, letterbox, and normalize each frame.",
      detail:
        "OpenCV decodes server video. RGB planes are normalized to 0–1 in NCHW order. Preserved aspect ratio allows output coordinates to map back to source pixels.",
    },
    {
      icon: Cpu,
      name: "Detection model",
      sub: "Execute YOLO11n on a compatible runtime.",
      detail:
        "The raw detection head returns center, size, and per-class scores. Class-aware non-maximum suppression removes redundant boxes.",
    },
    {
      icon: Focus,
      name: "Object tracking",
      sub: "Associate detections across a sequence.",
      detail:
        "FastAPI maintains one ByteTrack instance per stream. Its second association pass recovers weak detections. Browser mode uses lightweight IoU matching.",
    },
    {
      icon: ChartColumn,
      name: "Analytics engine",
      sub: "Aggregate unique IDs, categories, and line crossings.",
      detail:
        "Crossings use the tracked center and a deadband. Traffic density is observed vehicles per sampled frame. Speed requires a calibrated camera.",
    },
    {
      icon: Radio,
      name: "FastAPI and WebSockets",
      sub: "Return predictions and stream bounded updates.",
      detail:
        "A single in-flight frame per connection provides backpressure. The CPU worker rejects excess requests and enforces resolution, duration, and upload limits.",
    },
    {
      icon: CircuitBoard,
      name: "React dashboard",
      sub: "Overlay results and visualize measurements.",
      detail:
        "The console draws normalized boxes and trajectories. Benchmarks use real timed runs, and inspection reports are scoped to the caller’s session.",
    },
  ];
  const [index, I] = useState(0),
    n = nodes[index];
  return (
    <>
      <PageTitle
        label="SYSTEM"
        title="System architecture"
        sub="Follow a frame from input to inference, tracking, and analytics."
      />
      <div className="architecture">
        <section className="panel">
          <PanelTitle title="Processing pipeline" icon={<Waypoints />} />
          {nodes.map((x, i) => (
            <div key={x.name}>
              <button
                onClick={() => I(i)}
                className={"pipeline-node " + (i === index ? "chosen" : "")}
              >
                <x.icon size={19} />
                <span>{x.name}</span>
                <ArrowRight size={15} />
              </button>
              {i < nodes.length - 1 && (
                <ArrowDown className="flow-arrow" size={14} />
              )}
            </div>
          ))}
        </section>
        <section className="panel detail">
          <span className="icon-tile">
            <n.icon />
          </span>
          <h2>{n.name}</h2>
          <p>{n.sub}</p>
          <p>{n.detail}</p>
          <Meta
            title="Pipeline stage"
            value={index + 1 + " of " + nodes.length}
          />
          <Link to="studio" cls="text-btn">
            Open detection studio <ArrowRight size={14} />
          </Link>
        </section>
      </div>
    </>
  );
}
type Props = {
  base: string;
  token: string;
  connected: boolean;
  imageOnly?: boolean;
  connect: (base: string) => Promise<void>;
  setToken: (token: string) => void;
};
export function Docs({
  base,
  token,
  connected,
  imageOnly,
  connect,
  setToken,
}: Props) {
  const [url, U] = useState(base),
    [err, E] = useState(""),
    [busy, B] = useState(false);
  const sections = [
    [
      "Local installation",
      "Use Python 3.12, Node 22+, and the setup commands in README.md. Export YOLO11n once, build the frontend, and start Uvicorn. Docker Compose serves both parts on the same origin.",
    ],
    [
      "RTX 4060 and CUDA",
      "Install the CUDA-enabled PyTorch build and onnxruntime-gpu in a clean environment. Match CUDA and cuDNN to the runtime. Check /health for CUDAExecutionProvider. Start at 480 pixels and batch 4 for training.",
    ],
    [
      "Custom training",
      "Download the sample archive from Model training. Provide images/train, images/val, images/test and matching labels. Each row is class x-center y-center width height in normalized coordinates. Set ADMIN_TOKEN before starting the backend.",
    ],
    [
      "Deployment",
      "The static build in frontend/dist runs entirely in a browser. The Docker profile supports a CPU backend on a free Hugging Face Docker Space. Bundle the exported ONNX model at deploy time. Configure FRONTEND_ORIGIN for a separate frontend.",
    ],
    [
      "API reference",
      "The full backend serves interactive OpenAPI at /docs. POST /api/detect/image accepts multipart field file. Stream JPEG frames over /ws/detection. Training, export, benchmarking and configured RTSP capture need an operator token.",
    ],
    [
      "Licensing and limits",
      "Code and Ultralytics YOLO11n use AGPL-3.0. The Times Square image by Fie03 is cropped from Wikimedia Commons under CC BY-SA 3.0. The synthetic surface dataset is CC0. The detector recognizes 80 COCO classes. Validate custom defects on real held-out products.",
    ],
  ];
  return (
    <>
      <PageTitle
        label="SYSTEM"
        title="Documentation"
        sub="Connect a backend and find implementation, training, and deployment guides."
        action={
          <a
            href={
              "https://github.com/aryankumarmishra/Visiontrack-ai/archive/refs/heads/main.zip"
            }
            download
            className="btn secondary"
          >
            <Download size={14} />
            Source code
          </a>
        }
      />
      <section className="panel settings">
        <PanelTitle
          title="Backend connection"
          icon={<PlugZap />}
          right={
            <span className="mini">
              {connected ? "CONNECTED" : "BROWSER MODE"}
            </span>
          }
        />
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            B(true);
            E("");
            try {
              await connect(url);
            } catch (x) {
              E(errorText(x));
            } finally {
              B(false);
            }
          }}
        >
          <div className="form-row">
            <label>
              FastAPI URL
              <input
                type="url"
                value={url}
                onChange={(e) => U(e.target.value)}
                placeholder="http://localhost:7860"
              />
            </label>
            <label>
              Operator token (optional)
              <input
                autoComplete="off"
                type="password"
                disabled={imageOnly}
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Session only"
              />
            </label>
            <button className="btn primary" disabled={busy}>
              {busy ? "Checking…" : "Test connection"}
            </button>
          </div>
        </form>
        {imageOnly && (
          <p className="hint">
            Public demo connected · image inference only. Connect a full backend
            to enable operator tools.
          </p>
        )}
        <p className="hint">
          Use an HTTPS endpoint for a remote backend, or open the local server
          directly. Operator tokens stay in page memory.
        </p>
        {err && <p className="alert">{err}</p>}
        {connected && (
          <a
            className="text-btn"
            href={(base || location.origin) + "/docs"}
            target="_blank"
            rel="noreferrer"
          >
            Interactive API documentation <ArrowRight size={14} />
          </a>
        )}
      </section>
      <section className="panel beneath">
        <PanelTitle title="Engineering guide" icon={<BookOpen />} />
        {sections.map(([name, desc]) => (
          <details key={name}>
            <summary>{name}</summary>
            <p>{desc}</p>
          </details>
        ))}
      </section>
    </>
  );
}
