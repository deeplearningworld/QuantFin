"use client";
import { useMemo } from "react";
import type { LatencyTelemetry } from "@/types/trading";
import { AreaChart, Area, ResponsiveContainer, Tooltip } from "recharts";

interface Props {
  telemetry: LatencyTelemetry | null;
  history: LatencyTelemetry[];
}

function LatencyBar({ label, value, max }: { label: string; value: number; max: number }) {
  const pct = Math.min((value / max) * 100, 100);
  const color = pct < 50 ? "#3fb950" : pct < 80 ? "#e3b341" : "#f85149";
  return (
    <div className="space-y-0.5">
      <div className="flex justify-between text-xs font-mono">
        <span className="text-muted">{label}</span>
        <span style={{ color }}>{value.toFixed(1)} μs</span>
      </div>
      <div className="h-1.5 rounded-full bg-surface overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-200"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}

export function LatencyPanel({ telemetry, history }: Props) {
  const chartData = useMemo(
    () => history.slice(-60).map((t, i) => ({ i, total: t.total_latency_us })),
    [history]
  );

  return (
    <div className="space-y-4">
      {/* Sparkline */}
      <div className="h-16">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <defs>
              <linearGradient id="lat" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#58a6ff" stopOpacity={0.3} />
                <stop offset="95%" stopColor="#58a6ff" stopOpacity={0} />
              </linearGradient>
            </defs>
            <Area
              type="monotone"
              dataKey="total"
              stroke="#58a6ff"
              strokeWidth={1.5}
              fill="url(#lat)"
              dot={false}
              isAnimationActive={false}
            />
            <Tooltip
              contentStyle={{ background: "#161b22", border: "1px solid #21262d", fontSize: 11 }}
              formatter={(v: number) => [`${v.toFixed(1)} μs`, "total"]}
              labelFormatter={() => ""}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Bars */}
      <div className="space-y-2">
        <LatencyBar label="Ingest" value={telemetry?.ingest_latency_us ?? 0} max={500} />
        <LatencyBar label="Features" value={telemetry?.feature_latency_us ?? 0} max={500} />
        <LatencyBar label="Inference" value={telemetry?.inference_latency_us ?? 0} max={1000} />
        <LatencyBar label="Total" value={telemetry?.total_latency_us ?? 0} max={2000} />
      </div>

      {/* Throughput */}
      <div className="rounded bg-surface border border-border px-3 py-2 text-center">
        <p className="text-muted text-xs font-mono">throughput</p>
        <p className="text-accent text-lg font-mono font-bold">
          {(telemetry?.throughput_msgs_per_sec ?? 0).toFixed(0)}
          <span className="text-xs text-muted font-normal ml-1">msg/s</span>
        </p>
      </div>
    </div>
  );
}
