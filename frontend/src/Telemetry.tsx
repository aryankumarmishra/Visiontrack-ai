import { useEffect, useState } from "react";
import { AreaChart, Area, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import { Cpu } from "lucide-react";
import { PanelTitle, Meta } from "./ui";
import { api } from "./types";
type Sample = {
  cpu_percent: number;
  ram_mib: number;
  gpu_percent?: number;
  vram_mib?: number;
  active: string;
};
export function Telemetry({ base }: { base: string }) {
  const [series, U] = useState<Sample[]>([]),
    [error, E] = useState("");
  useEffect(() => {
    let live = true;
    let timeout: number;
    async function poll() {
      try {
        const s = await (await api(base, "/api/hardware")).json();
        if (live) {
          U((a) => [...a.slice(-39), s]);
          E("");
        }
      } catch {
        if (live) E("Telemetry unavailable");
      } finally {
        if (live) timeout = window.setTimeout(poll, 3000);
      }
    }
    poll();
    return () => {
      live = false;
      clearTimeout(timeout);
    };
  }, [base]);
  const last = series.at(-1);
  return (
    <section className="panel beneath">
      <PanelTitle title="Live hardware utilization" icon={<Cpu />} />
      {last ? (
        <>
          <Meta title="Execution provider" value={last.active} />
          <Meta title="RAM (process RSS)" value={last.ram_mib + " MiB"} />
          {last.vram_mib != null && (
            <Meta title="GPU memory in use" value={last.vram_mib + " MiB"} />
          )}
          <div className="chart short">
            <ResponsiveContainer>
              <AreaChart data={series}>
                <YAxis domain={[0, 100]} hide />
                <Tooltip contentStyle={{ background: "#18202c" }} />
                <Area
                  dataKey="cpu_percent"
                  name="CPU %"
                  stroke="#42d9d2"
                  fill="#19363b"
                  isAnimationActive={false}
                />
                {last.gpu_percent != null && (
                  <Area
                    dataKey="gpu_percent"
                    name="GPU %"
                    stroke="#ae91f4"
                    fill="#2a2044"
                    isAnimationActive={false}
                  />
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </>
      ) : (
        <span className="hint">{error || "Reading hardware counters…"}</span>
      )}
    </section>
  );
}
