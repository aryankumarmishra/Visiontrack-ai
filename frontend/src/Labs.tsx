import { fixedSize } from "./model";
import { Telemetry } from "./Telemetry";
import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  ArrowRight,
  Box,
  ChartColumn,
  Cpu,
  Download,
  FlaskConical,
  Layers,
  LockKeyhole,
  Play,
  PlugZap,
  ScanLine,
  Upload,
} from "lucide-react";
import { PageTitle, PanelTitle, Meta, useAsset, Monitor, Link } from "./ui";
import {
  type Bench,
  type Frame,
  api,
  asset,
  download,
  errorText,
  form,
} from "./types";
type Props = { base: string; connected: boolean; token: string };
const theme = {
  background: "#16202c",
  border: "1px solid #303a49",
  borderRadius: 7,
  color: "#eaf1fa",
};
export function Performance({ base, connected, token }: Props) {
  const reference = useAsset<Bench>("benchmark.json"),
    [test, set] = useState<Bench | null>(null),
    [count, N] = useState(5),
    [size, S] = useState(fixedSize || 480),
    [mode, choose] = useState("browser"),
    [busy, run] = useState(false),
    [err, E] = useState("");
  const b = test || reference;
  async function measure() {
    run(true);
    E("");
    try {
      if (mode === "backend") {
        set(
          await (
            await api(
              base,
              "/api/benchmark",
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ size, repeats: count }),
              },
              token,
            )
          ).json(),
        );
        return;
      }
      const { infer, sampleCanvas } = await import("./browser"),
        canvas = await sampleCanvas(),
        samples: number[] = [],
        all: number[] = [];
      for (let i = 0; i < 3 + count; i++) {
        const f = await infer(canvas, size, 0.35, 0.45);
        if (i >= 3) {
          samples.push(f.inference_ms);
          all.push(f.processing_ms);
        }
      }
      const sorted = [...samples].sort((a, b) => a - b),
        mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length;
      const quant = (p: number) => {
        const n = (sorted.length - 1) * p;
        return (
          sorted[Math.floor(n)] +
          (sorted[Math.ceil(n)] - sorted[Math.floor(n)]) * (n % 1)
        );
      };
      set({
        size: fixedSize || size,
        repeats: count,
        threads: 1,
        precision: "FP32",
        warmup: 3,
        skipped: {},
        timestamp: Date.now() / 1000,
        rows: [
          {
            engine: "Browser WASM CPU",
            fps: 1000 / mean(all),
            inference_ms: mean(samples),
            p50_ms: quant(0.5),
            p95_ms: quant(0.95),
            end_to_end_ms: mean(all),
            model_mib: 10.07,
            samples_ms: samples,
          },
        ],
      });
    } catch (e) {
      E(errorText(e));
    } finally {
      run(false);
    }
  }
  return (
    <>
      <PageTitle
        label="ENGINEERING TOOLS"
        title="Performance lab"
        sub="Compare measured throughput, latency, and resource use on identical inputs."
      />
      <section className="panel">
        <PanelTitle icon={<FlaskConical />} title="Benchmark configuration" />
        <div className="form-row">
          <label>
            Runtime
            <select value={mode} onChange={(e) => choose(e.target.value)}>
              <option value="browser">This browser · WASM</option>
              <option value="backend" disabled={!connected || !token}>
                FastAPI · operator access
              </option>
            </select>
          </label>
          <label>
            Input size
            <select
              value={mode === "browser" && fixedSize ? fixedSize : size}
              disabled={mode === "browser" && !!fixedSize}
              onChange={(e) => S(+e.target.value)}
            >
              {[320, 480, 640].map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          <label>
            Timed runs
            <select value={count} onChange={(e) => N(+e.target.value)}>
              {[5, 10, 20].map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          <button disabled={busy} className="btn primary" onClick={measure}>
            <Play size={15} />
            {busy ? "Benchmarking…" : "Run benchmark"}
          </button>
        </div>
        {err && <p className="alert">{err}</p>}
      </section>
      {b && (
        <>
          <div className="section-head">
            <div>
              <div className="eyebrow">
                <i />
                {test ? "CURRENT RUN" : "RECORDED CPU BENCHMARK"}
              </div>
              <h2>Inference comparison</h2>
              <p>
                {b.repeats} timed passes · {b.warmup} warm-ups · {b.size} ×{" "}
                {b.size} · {b.precision} · {b.threads} thread
                {b.threads !== 1 ? "s" : ""}
              </p>
            </div>
            <button
              className="btn secondary"
              onClick={() => download(b, "benchmark.json")}
            >
              <Download size={14} />
              Export
            </button>
          </div>
          <div className="two-col">
            <section className="panel">
              <PanelTitle icon={<ChartColumn />} title="End-to-end FPS" />
              <div className="chart">
                <ResponsiveContainer>
                  <BarChart data={b.rows} margin={{ left: 0, right: 12 }}>
                    <CartesianGrid stroke="#26303b" vertical={false} />
                    <XAxis dataKey="engine" stroke="#8496a8" fontSize={11} />
                    <YAxis stroke="#8496a8" fontSize={11} />
                    <Tooltip contentStyle={theme} />
                    <Bar
                      dataKey="fps"
                      fill="#45d9d4"
                      radius={[4, 4, 0, 0]}
                      maxBarSize={48}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
            <section className="panel">
              <PanelTitle icon={<Activity />} title="Inference latency · ms" />
              <div className="chart">
                <ResponsiveContainer>
                  <AreaChart
                    data={
                      b.rows[0].samples_ms?.map((ms, i) => ({
                        i: i + 1,
                        ms,
                      })) || []
                    }
                  >
                    <CartesianGrid stroke="#26303b" vertical={false} />
                    <XAxis dataKey="i" fontSize={11} stroke="#8496a8" />
                    <YAxis stroke="#8496a8" fontSize={11} />
                    <Tooltip contentStyle={theme} />
                    <Area
                      dataKey="ms"
                      stroke="#b092fa"
                      fill="#36304e"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>
          <section className="panel beneath">
            <PanelTitle icon={<Cpu />} title="Runtime measurements" />
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Engine",
                      "Mean",
                      "P50",
                      "P95",
                      "End to end",
                      "Model",
                      "RAM",
                      "CPU",
                    ].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {b.rows.map((r) => (
                    <tr key={r.engine}>
                      <td>{r.engine}</td>
                      {[
                        r.inference_ms,
                        r.p50_ms,
                        r.p95_ms,
                        r.end_to_end_ms,
                      ].map((x, i) => (
                        <td key={i}>{x.toFixed(1)} ms</td>
                      ))}
                      <td>{r.model_mib} MiB</td>
                      <td>{r.rss_mib ?? "—"}</td>
                      <td>
                        {r.process_cpu_percent != null
                          ? r.process_cpu_percent + "%"
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="hint">
              RAM is process RSS in MiB. CPU use spans all worker threads.
              Reference timings exclude network and display.
            </p>
            {Object.keys(b.skipped).length > 0 && (
              <p className="hint">
                Unavailable on this host · {Object.keys(b.skipped).join(" · ")}
              </p>
            )}
            {test && (
              <button className="text-btn" onClick={() => set(null)}>
                View reference run <ArrowRight size={13} />
              </button>
            )}
          </section>
        </>
      )}
      {connected && <Telemetry base={base} />}
    </>
  );
}
type TrainingState = {
  id?: string;
  state: string;
  history: Record<string, number>[];
  checkpoints?: string[];
};
export function Training({ base, connected, token }: Props) {
  const [dataset, D] = useState(""),
    [counts, C] = useState<Record<string, number>>({}),
    [epochs, E] = useState(20),
    [batch, B] = useState(4),
    [size, S] = useState(480),
    [lr, L] = useState(0.001),
    [state, update] = useState<TrainingState>({ state: "idle", history: [] }),
    [msg, M] = useState(""),
    [busy, W] = useState(false);
  const ready = connected && !!token;
  useEffect(() => {
    if (!ready) return;
    let active = true;
    const refresh = () =>
      api(base, "/api/training/status", {}, token)
        .then((r) => r.json())
        .then((j) => {
          if (active) update(j);
        })
        .catch((e) => {
          if (active) M(errorText(e));
        });
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [base, ready, token]);
  async function task(fn: () => Promise<void>) {
    W(true);
    M("");
    try {
      await fn();
    } catch (e) {
      M(errorText(e));
    } finally {
      W(false);
    }
  }
  async function upload(f: File) {
    await task(async () => {
      const r = await (
        await api(
          base,
          "/api/datasets",
          { method: "POST", body: form(f) },
          token,
        )
      ).json();
      D(r.id);
      C(r.splits);
    });
  }
  return (
    <>
      <PageTitle
        label="ENGINEERING TOOLS"
        title="Model training"
        sub="Validate YOLO annotations, fine-tune a checkpoint, and export your model."
        action={
          <a
            className="btn secondary"
            href={asset("surface-sample.zip")}
            download
          >
            <Download size={15} />
            Sample dataset
          </a>
        }
      />
      {!ready && (
        <div className="notice">
          <LockKeyhole size={18} />
          <span>
            Connect an operator-enabled backend to upload data and start
            training.
          </span>
          <Link to="docs">
            Connection settings <ArrowRight size={13} />
          </Link>
        </div>
      )}
      <div className="two-col">
        <section className="panel settings">
          <PanelTitle icon={<Layers />} title="Dataset and hyperparameters" />
          <fieldset disabled={!ready || busy || state.state === "running"}>
            <label>
              YOLO dataset archive
              <input
                type="file"
                accept=".zip"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) upload(f);
                }}
              />
            </label>
            {dataset && (
              <p className="hint">
                Validated ·{" "}
                {Object.entries(counts)
                  .map(([s, n]) => n + " " + s)
                  .join(" · ")}
              </p>
            )}
            <div className="form-row">
              <label>
                Epochs
                <input
                  type="number"
                  min={1}
                  max={300}
                  value={epochs}
                  onChange={(e) => E(+e.target.value)}
                />
              </label>
              <label>
                Batch size
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={batch}
                  onChange={(e) => B(+e.target.value)}
                />
              </label>
            </div>
            <div className="form-row">
              <label>
                Resolution
                <select value={size} onChange={(e) => S(+e.target.value)}>
                  {[320, 480, 640].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
              </label>
              <label>
                Learning rate
                <input
                  type="number"
                  step=".0001"
                  min=".000001"
                  max=".1"
                  value={lr}
                  onChange={(e) => L(+e.target.value)}
                />
              </label>
            </div>
            <button
              className="btn primary"
              disabled={!dataset}
              onClick={() =>
                task(async () =>
                  update(
                    await (
                      await api(
                        base,
                        "/api/training/start",
                        {
                          method: "POST",
                          headers: { "Content-Type": "application/json" },
                          body: JSON.stringify({
                            dataset,
                            epochs,
                            batch,
                            imgsz: size,
                            lr,
                          }),
                        },
                        token,
                      )
                    ).json(),
                  ),
                )
              }
            >
              <Play size={14} />
              Start training
            </button>
          </fieldset>
          {msg && <p className="alert">{msg}</p>}
        </section>
        <section className="panel">
          <PanelTitle
            icon={<Activity />}
            title="Training progress"
            right={<span className="mini">{state.state.toUpperCase()}</span>}
          />
          {state.history.length ? (
            <div className="chart">
              <ResponsiveContainer>
                <AreaChart data={state.history}>
                  <XAxis dataKey="epoch" />
                  <YAxis />
                  <Tooltip contentStyle={theme} />
                  {[
                    "train/box_loss",
                    "metrics/precision(B)",
                    "metrics/recall(B)",
                  ].map((k, i) => (
                    <Area
                      key={k}
                      dataKey={k}
                      stroke={["#45d9d4", "#ab90ff", "#ffc67a"][i]}
                      fill="none"
                    />
                  ))}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty large">
              <Activity />
              <h3>No epoch measurements yet</h3>
              <p>Loss, precision, and recall appear after validation.</p>
            </div>
          )}
          {state.state === "running" && (
            <button
              className="btn secondary"
              onClick={() =>
                task(async () =>
                  update(
                    await (
                      await api(
                        base,
                        "/api/training/current",
                        { method: "DELETE" },
                        token,
                      )
                    ).json(),
                  ),
                )
              }
            >
              Cancel training
            </button>
          )}
          {state.checkpoints?.length ? (
            <>
              <Meta
                title="Saved checkpoints"
                value={state.checkpoints.join(", ")}
              />
              <button
                className="btn secondary"
                disabled={busy || state.state === "running"}
                onClick={() =>
                  task(async () => {
                    const r = await api(
                      base,
                      "/api/models/export",
                      {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ version: state.id }),
                      },
                      token,
                    );
                    const u = URL.createObjectURL(await r.blob());
                    const a = document.createElement("a");
                    a.href = u;
                    a.download = state.id + ".onnx";
                    a.click();
                    setTimeout(() => URL.revokeObjectURL(u), 1000);
                  })
                }
              >
                <Download size={14} />
                Export ONNX
              </button>
            </>
          ) : null}
        </section>
      </div>
    </>
  );
}
export function Defects({ base, connected }: Props) {
  const [ready, R] = useState(false),
    [out, O] = useState<(Frame & { verdict: string }) | null>(null),
    [pic, P] = useState(""),
    [msg, M] = useState(""),
    [busy, B] = useState(false),
    [reports, H] = useState<any[]>([]),
    [percent, Q] = useState<number | null>(null);
  async function refresh() {
    if (!connected) return;
    const r = await (await api(base, "/api/reports")).json();
    H(r.filter((x: any) => x.kind === "inspection"));
    Q((await (await api(base, "/api/analytics")).json()).defect_percent);
  }
  useEffect(() => {
    R(false);
    if (connected) {
      api(base, "/api/models")
        .then((r) => r.json())
        .then((x) => R(x.defect.ready))
        .catch(() => {});
      refresh().catch(() => {});
    }
  }, [base, connected]);
  useEffect(
    () => () => {
      if (pic) URL.revokeObjectURL(pic);
    },
    [pic],
  );
  async function inspect(f: File) {
    B(true);
    M("");
    try {
      const o = await (
        await api(base, "/api/inspect", { method: "POST", body: form(f) })
      ).json();
      P(URL.createObjectURL(f));
      O(o);
      await refresh();
    } catch (e) {
      M(errorText(e));
    } finally {
      B(false);
    }
  }
  return (
    <>
      <PageTitle
        label="QUALITY CONTROL"
        title="Defect inspection"
        sub="Localize visible surface defects using a separately trained inspection model."
      />
      <div className="two-col">
        <section className="panel">
          <PanelTitle icon={<ScanLine />} title="Surface inspection" />
          {out ? (
            <Monitor frame={out} label={out.verdict}>
              <img src={pic} alt="Inspected product" />
            </Monitor>
          ) : (
            <div className="empty large">
              <Box />
              <h3>
                {ready ? "Model ready for inspection" : "Custom model required"}
              </h3>
              <p>
                {ready
                  ? "Upload a product image to inspect its surface."
                  : "Train and validate a defect detector, then set DEFECT_MODEL on your backend."}
              </p>
              <Link cls="text-btn" to="training">
                Open model training <ArrowRight size={14} />
              </Link>
            </div>
          )}
          <label>
            Product image
            <input
              disabled={!ready || busy}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) inspect(f);
              }}
            />
          </label>
          {msg && <p className="alert">{msg}</p>}
        </section>
        <section className="panel">
          <PanelTitle icon={<Layers />} title="Inspection history" />
          <Meta title="Inspected products" value={reports.length} />
          <Meta
            title="Defect percentage"
            value={percent == null ? "—" : percent + "%"}
          />
          {reports.length ? (
            reports.map((r) => (
              <Meta
                key={r.id}
                title={new Date(r.created * 1000).toLocaleDateString()}
                value={r.summary.verdict}
              />
            ))
          ) : (
            <p className="empty">No saved inspections for this session.</p>
          )}
          <button
            className="btn secondary"
            disabled={!reports.length}
            onClick={() => download(reports, "inspection-reports.json")}
          >
            <Download size={14} />
            Download reports
          </button>
        </section>
      </div>
    </>
  );
}
