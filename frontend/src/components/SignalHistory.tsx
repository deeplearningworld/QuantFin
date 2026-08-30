"use client";
import { useMemo } from "react";
import {
  ComposedChart, Line, ReferenceLine,
  XAxis, YAxis, Tooltip, ResponsiveContainer, Area,
} from "recharts";
import type { InferencePrediction } from "@/types/trading";

interface Props { history: InferencePrediction[] }

export function SignalHistory({ history }: Props) {
  const data = useMemo(() =>
    history.slice(-150).map((p) => ({
      t: new Date(p.timestamp / 1000).toLocaleTimeString("en-US", { hour12: false }),
      ema: p.ema_prob_up,
      raw: p.direction_prob_up,
      mid: p.features.mid_price,
    })),
    [history]
  );

  if (data.length < 5) return (
    <div className="flex items-center justify-center h-28 text-muted text-xs font-mono">
      collecting signal history…
    </div>
  );

  return (
    <ResponsiveContainer width="100%" height={140}>
      <ComposedChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
        <defs>
          <linearGradient id="bullZone" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3fb950" stopOpacity={0.15} />
            <stop offset="100%" stopColor="#3fb950" stopOpacity={0} />
          </linearGradient>
          <linearGradient id="bearZone" x1="0" y1="1" x2="0" y2="0">
            <stop offset="0%" stopColor="#f85149" stopOpacity={0.15} />
            <stop offset="100%" stopColor="#f85149" stopOpacity={0} />
          </linearGradient>
        </defs>
        <XAxis dataKey="t" tick={{ fontSize: 8, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false} axisLine={false} interval={Math.floor(data.length / 4)} />
        <YAxis domain={[0, 1]} tick={{ fontSize: 8, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false} axisLine={false} width={28}
          tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
        <Tooltip
          contentStyle={{ background: "#161b22", border: "1px solid #21262d", fontSize: 10, fontFamily: "monospace" }}
          formatter={(v: number, name: string) => [`${(v * 100).toFixed(2)}%`, name === "ema" ? "EMA P(up)" : "Raw P(up)"]}
          labelFormatter={(l) => `${l}`}
        />
        {/* LONG zone */}
        <ReferenceLine y={0.57} stroke="#3fb950" strokeDasharray="3 2" strokeWidth={1} />
        {/* SHORT zone */}
        <ReferenceLine y={0.43} stroke="#f85149" strokeDasharray="3 2" strokeWidth={1} />
        {/* 50% neutral */}
        <ReferenceLine y={0.5} stroke="#8b949e" strokeDasharray="2 3" strokeWidth={1} />

        {/* Raw (faint) */}
        <Line type="monotone" dataKey="raw" stroke="#58a6ff" strokeWidth={0.8}
          dot={false} isAnimationActive={false} strokeOpacity={0.4} />
        {/* EMA (bold) */}
        <Line type="monotone" dataKey="ema" stroke="#58a6ff" strokeWidth={2}
          dot={false} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
