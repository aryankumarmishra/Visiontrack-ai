import { useEffect, useState, type ReactNode } from "react";
import { ArrowUpRight, Maximize, Radio, Focus } from "lucide-react";
import { asset, color, type Frame } from "./types";
export function Link({
  to,
  children,
  cls = "",
}: {
  to: string;
  children: ReactNode;
  cls?: string;
}) {
  return (
    <a className={cls} href={"#" + to}>
      {children}
    </a>
  );
}
export function PageTitle({
  label,
  title,
  sub,
  action,
}: {
  label: string;
  title: string;
  sub: string;
  action?: ReactNode;
}) {
  return (
    <header className="page-title">
      <div>
        <div className="eyebrow">
          <i />
          {label}
        </div>
        <h1>{title}</h1>
        <p>{sub}</p>
      </div>
      {action}
    </header>
  );
}
export function PanelTitle({
  icon,
  title,
  right,
}: {
  icon: ReactNode;
  title: string;
  right?: ReactNode;
}) {
  return (
    <div className="panel-title">
      <div>
        {icon}
        <h2>{title}</h2>
      </div>
      {right}
    </div>
  );
}
export function Boxes({
  frame,
  line,
}: {
  frame?: Frame | null;
  line?: number;
}) {
  return (
    <div className="boxes" aria-hidden="true">
      {line != null && (
        <div className="count-line" style={{ top: line * 100 + "%" }}>
          <small>COUNT LINE</small>
        </div>
      )}
      {frame?.detections.map((d, i) => (
        <div
          key={d.id ?? i}
          className="bbox"
          style={{
            left: d.box[0] * 100 + "%",
            top: d.box[1] * 100 + "%",
            width: (d.box[2] - d.box[0]) * 100 + "%",
            height: (d.box[3] - d.box[1]) * 100 + "%",
            color: color(d.label),
          }}
        >
          <span style={{ background: color(d.label) }}>
            {d.label}
            {d.id ? " #" + d.id : ""} <b>{Math.round(d.score * 100)}%</b>
          </span>
        </div>
      ))}
      <svg
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
        className="trails"
      >
        {frame?.detections
          .filter((x) => x.trail?.length)
          .map((d) => (
            <polyline
              key={d.id}
              vectorEffect="non-scaling-stroke"
              fill="none"
              strokeWidth="1.5"
              stroke={color(d.label)}
              points={d
                .trail!.map((p) => p[0] * 1000 + "," + p[1] * 1000)
                .join(" ")}
            />
          ))}
      </svg>
    </div>
  );
}
export function Monitor({
  frame,
  children,
  label = "REFERENCE FRAME",
  line,
}: {
  frame?: Frame | null;
  children?: ReactNode;
  label?: string;
  line?: number;
}) {
  return (
    <div className="monitor">
      <div
        className="media-plane"
        style={{
          aspectRatio: frame ? frame.width + "/" + frame.height : "16 / 9",
        }}
      >
        {children || (
          <img
            src={asset("intersection.jpg")}
            alt="Night traffic beneath the illuminated billboards in Times Square"
          />
        )}
        <Boxes frame={frame} line={line} />
      </div>
      <div className="monitor-top">
        <span>
          <Radio size={12} />
          {label}
        </span>
        <button
          aria-label="Enter full screen"
          title="Full screen"
          onClick={(e) => {
            const host = e.currentTarget.closest(".monitor");
            if (document.fullscreenElement) document.exitFullscreen();
            else host?.requestFullscreen?.().catch(() => {});
          }}
        >
          <Maximize size={15} />
        </button>
      </div>
      <div className="sight s1" />
      <div className="sight s2" />
    </div>
  );
}
export function Meta({ title, value }: { title: string; value: ReactNode }) {
  return (
    <div className="meta">
      <span>{title}</span>
      <strong>{value}</strong>
    </div>
  );
}
export function Classes({ frame }: { frame: Frame | null }) {
  const groups: Record<string, number> = {};
  frame?.detections.forEach(
    (d) => (groups[d.label] = (groups[d.label] || 0) + 1),
  );
  const entries = Object.entries(groups).sort((a, b) => b[1] - a[1]);
  const total = frame?.detections.length || 0;
  return (
    <section className="panel classes">
      <PanelTitle
        icon={<Focus />}
        title="Object distribution"
        right={<span className="mini">FRAME</span>}
      />
      {entries.length ? (
        <>
          <div className="stackbar">
            {entries.map(([k, n]) => (
              <i key={k} style={{ flex: n, background: color(k) }} />
            ))}
          </div>
          {entries.map(([k, n]) => (
            <div key={k} className="class-row">
              <i style={{ background: color(k) }} />
              <span>{k}</span>
              <b>{n}</b>
              <small>{Math.round((n / total) * 100)}%</small>
            </div>
          ))}
        </>
      ) : (
        <div className="empty">No objects in this frame.</div>
      )}
    </section>
  );
}
export function useAsset<T>(file: string) {
  const [v, set] = useState<T | null>(null);
  useEffect(() => {
    let live = true;
    fetch(asset(file))
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then((j) => {
        if (live) set(j);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [file]);
  return v;
}
export function ActionLink({
  to,
  children,
}: {
  to: string;
  children: ReactNode;
}) {
  return (
    <Link cls="action-link" to={to}>
      {children}
      <ArrowUpRight size={14} />
    </Link>
  );
}
