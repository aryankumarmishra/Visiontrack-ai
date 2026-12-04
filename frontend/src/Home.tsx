import { useState } from "react";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Box,
  Boxes as BoxesIcon,
  Camera,
  ChartNoAxesCombined,
  Cpu,
  Focus,
  GitBranch,
  Layers,
  ScanLine,
  Timer,
  TrafficCone,
  Workflow,
  Zap,
} from "lucide-react";
import { AreaChart, Area, ResponsiveContainer, Tooltip } from "recharts";
import {
  PageTitle,
  PanelTitle,
  Monitor,
  Classes,
  Meta,
  Link,
  useAsset,
} from "./ui";
import { type Bench, type Frame, errorText } from "./types";
export default function Home() {
  const ref = useAsset<Frame>("reference.json"),
    bench = useAsset<Bench>("benchmark.json"),
    [result, set] = useState<Frame | null>(null),
    [busy, wait] = useState(false),
    [error, fail] = useState("");
  const frame = result || ref,
    row = bench?.rows[0],
    classes = new Set(frame?.detections.map((x) => x.label)).size;
  async function run() {
    wait(true);
    fail("");
    try {
      const { infer, sampleCanvas } = await import("./browser");
      set(await infer(await sampleCanvas(), 640, 0.35, 0.45));
    } catch (e) {
      fail(errorText(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <PageTitle
        label="OPERATIONS CONSOLE"
        title="Workspace overview"
        sub="Monitor detections, inspect model output, and explore your vision pipeline."
        action={
          <Link to="studio" cls="btn primary">
            <ScanLine size={16} /> Launch studio <ArrowRight size={15} />
          </Link>
        }
      />
      <div className="metric-grid">
        {[
          {
            icon: Focus,
            name: "Detected objects",
            value: frame?.detections.length,
            unit: "",
            foot: "Current frame",
            tone: "cyan",
          },
          {
            icon: Layers,
            name: "Object classes",
            value: frame ? classes : null,
            unit: "",
            foot: "Distinct categories",
            tone: "purple",
          },
          {
            icon: Timer,
            name: "Inference latency",
            value: frame?.inference_ms.toFixed(1),
            unit: "ms",
            foot: result ? "Browser run" : "Reference CPU run",
            tone: "amber",
          },
          {
            icon: Zap,
            name: "Processing rate",
            value: row?.fps,
            unit: "FPS",
            foot: "CPU benchmark",
            tone: "green",
          },
        ].map((m) => (
          <section className={"metric " + m.tone} key={m.name}>
            <div>
              <span className="icon-tile">
                <m.icon size={17} />
              </span>
              <span>{m.name}</span>
            </div>
            <strong>
              {m.value ?? "—"}
              <small>{m.unit}</small>
            </strong>
            <p>
              <i />
              {m.foot}
            </p>
          </section>
        ))}
      </div>
      <div className="home-grid">
        <section className="panel feed">
          <PanelTitle
            icon={<ScanLine />}
            title="Detection monitor"
            right={
              <span className="pill">
                <i />
                {result ? "Browser result" : "Sample scene"}
              </span>
            }
          />
          <Monitor frame={frame} label="CAM 01 · TIMES SQUARE" />
          <div className="monitor-footer">
            <div>
              <h3>Manhattan street traffic</h3>
              <p>
                <Camera size={12} /> New York City <b>·</b> YOLO11n
              </p>
            </div>
            <button className="btn secondary" onClick={run} disabled={busy}>
              <Zap size={14} />
              {busy ? "Processing…" : "Run detection"}
            </button>
          </div>
          {error && (
            <p role="alert" className="alert">
              {error}
            </p>
          )}
        </section>
        <div className="side-panels">
          <section className="panel runtime">
            <PanelTitle icon={<Cpu />} title="Inference runtime" />
            <Meta title="Detector" value="YOLO11n" />
            <Meta
              title="Execution"
              value={result ? "Browser WASM" : "ONNX Runtime"}
            />
            <Meta title="Precision" value="FP32" />
            <Meta title="Input tensor" value="640 × 640" />
          </section>
          <Classes frame={frame} />
        </div>
      </div>
      <div className="section-head">
        <div>
          <div className="eyebrow">
            <i />
            ENGINEERING TOOLS
          </div>
          <h2>Explore the workspace</h2>
        </div>
      </div>
      <div className="tools-grid">
        {[
          {
            url: "traffic",
            icon: TrafficCone,
            title: "Traffic intelligence",
            sub: "Track vehicles and count crossings.",
            tone: "cyan",
          },
          {
            url: "performance",
            icon: ChartNoAxesCombined,
            title: "Performance lab",
            sub: "Compare inference engines and latency.",
            tone: "purple",
          },
          {
            url: "training",
            icon: Workflow,
            title: "Model training",
            sub: "Train and export custom detectors.",
            tone: "amber",
          },
        ].map((m) => (
          <Link key={m.url} cls={"tool " + m.tone} to={m.url}>
            <div>
              <span className="icon-tile">
                <m.icon size={20} />
              </span>
              <ArrowUpRight size={16} />
            </div>
            <h3>{m.title}</h3>
            <p>{m.sub}</p>
          </Link>
        ))}
      </div>
      {row?.samples_ms && (
        <section className="panel beneath">
          <PanelTitle
            icon={<Activity />}
            title="Reference inference latency"
            right={<span className="mini">{bench?.repeats} SAMPLES · MS</span>}
          />
          <div className="chart short">
            <ResponsiveContainer>
              <AreaChart data={row.samples_ms.map((ms, i) => ({ ms, i }))}>
                <Tooltip />
                <Area
                  dataKey="ms"
                  type="monotone"
                  stroke="#3bdedb"
                  fill="#164348"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </>
  );
}
