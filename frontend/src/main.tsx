import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  Activity,
  AudioWaveform,
  BookOpen,
  Boxes,
  ChevronRight,
  ChartNoAxesCombined,
  CircuitBoard,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Network,
  PanelLeftClose,
  ScanLine,
  SlidersHorizontal,
  SquareDashedMousePointer,
  TrafficCone,
  Workflow,
  X,
} from "lucide-react";
import "@fontsource-variable/dm-sans/wght.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./style.css";
import Home from "./Home";
import Studio from "./Studio";
import { Defects, Performance, Training } from "./Labs";
import { Architecture, Docs } from "./Guide";
import { asset } from "./types";
const groups = [
  {
    name: "WORKSPACE",
    items: [
      ["overview", "Overview", LayoutDashboard],
      ["studio", "Detection studio", ScanLine],
      ["traffic", "Traffic intelligence", TrafficCone],
      ["defects", "Defect inspection", SquareDashedMousePointer],
    ],
  },
  {
    name: "LABORATORY",
    items: [
      ["training", "Model training", Workflow],
      ["performance", "Performance lab", ChartNoAxesCombined],
    ],
  },
  {
    name: "SYSTEM",
    items: [
      ["architecture", "Architecture", Network],
      ["docs", "Documentation", BookOpen],
    ],
  },
] as const;
function App() {
  const [route, R] = useState(location.hash.slice(1) || "overview"),
    [open, O] = useState(false),
    [base, B] = useState(
      localStorage.getItem("vt-base") || import.meta.env.VITE_API_URL || "",
    ),
    [connected, C] = useState(false),
    [token, T] = useState(""),
    [profile, P] = useState(""),
    reduce = useReducedMotion();
  useEffect(() => {
    const fn = () => {
      R(location.hash.slice(1) || "overview");
      O(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", fn);
    return () => window.removeEventListener("hashchange", fn);
  }, []);
  async function connect(raw: string) {
    const value = raw.trim().replace(/\/$/, "");
    const u = new URL(value || location.origin);
    if (!["http:", "https:"].includes(u.protocol) || u.username || u.password)
      throw Error("Enter a valid HTTP or HTTPS URL.");
    const r = await fetch(value + "/health", {
      signal: AbortSignal.timeout(12000),
    });
    if (!r.ok) throw Error("Backend health check failed.");
    const j = await r.json();
    if (j.status !== "ready" || !j.provider)
      throw Error("Backend did not report a ready model.");
    if (base !== value) T("");
    B(value);
    C(true);
    P(j.mode || "full");
    localStorage.setItem("vt-base", value);
  }
  useEffect(() => {
    connect(base).catch(() => C(false));
  }, []);
  const nav = groups.flatMap((g) => [...g.items]),
    current = nav.find((v) => v[0] === route),
    title = current?.[1] || "Overview";
  useEffect(() => {
    document.title = title + " · VisionTrack AI";
  }, [title]);
  const props = {
    base,
    connected: connected && profile !== "image-only",
    token,
  };
  return (
    <div className="shell">
      {open && (
        <button
          className="scrim"
          aria-label="Close navigation"
          onClick={() => O(false)}
        />
      )}
      <aside className={open ? "sidebar open" : "sidebar"}>
        <a className="brand" href="#overview">
          <img src={asset("mark.svg")} alt="" />
          <span>
            VisionTrack <b>AI</b>
          </span>
        </a>
        <button
          className="mobile-close"
          onClick={() => O(false)}
          aria-label="Close navigation"
        >
          <X />
        </button>
        <nav>
          {groups.map((g) => (
            <div className="nav-group" key={g.name}>
              <h2>{g.name}</h2>
              {g.items.map(([path, label, Icon]) => (
                <a
                  key={path}
                  href={"#" + path}
                  className={path === route ? "active" : ""}
                  aria-current={path === route ? "page" : undefined}
                >
                  <Icon size={17} />
                  {label}
                  {path === route && <i />}
                </a>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="sys-icon">
            <CircuitBoard size={19} />
          </div>
          <div>
            <strong>Vision engine</strong>
            <small>
              <i />
              {connected ? "Backend connected" : "On-device mode"}
            </small>
          </div>
        </div>
      </aside>
      <main>
        <div className="topbar">
          <div>
            <button
              aria-label="Open navigation"
              className="mobile-menu"
              onClick={() => O(true)}
            >
              <Menu size={20} />
            </button>
            <span className="crumb-icon">
              <Boxes size={16} />
            </span>
            <span>Workspace</span>
            <ChevronRight size={13} />
            <strong>{title}</strong>
          </div>
          <span className="version">
            <i /> Console online
          </span>
        </div>
        <div className="content">
          <AnimatePresence mode="wait">
            <motion.div
              key={route}
              initial={reduce ? false : { opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0.4 }}
              transition={{ duration: 0.13 }}
            >
              {route === "studio" || route === "traffic" ? (
                <Studio
                  key={route}
                  traffic={route === "traffic"}
                  backend={base}
                  connected={connected}
                  imageOnly={profile === "image-only"}
                />
              ) : route === "performance" ? (
                <Performance {...props} />
              ) : route === "training" ? (
                <Training {...props} />
              ) : route === "defects" ? (
                <Defects {...props} />
              ) : route === "architecture" ? (
                <Architecture />
              ) : route === "docs" ? (
                <Docs
                  {...props}
                  connected={connected}
                  imageOnly={connected && profile === "image-only"}
                  connect={connect}
                  setToken={T}
                />
              ) : (
                <Home />
              )}
            </motion.div>
          </AnimatePresence>
          <footer>
            <span>VisionTrack AI</span>
            <span>Computer vision workspace</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
