"use client";
import { useMemo } from "react";
import {
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import type { InferencePrediction } from "@/types/trading";

interface Props {
  history: InferencePrediction[];
}

export function MicroPriceChart({ history }: Props) {
  const data = useMemo(() => {
    const slice = history.slice(-120);
    return slice.map((p) => ({
      t: new Date(p.timestamp / 1000).toLocaleTimeString("en-US", { hour12: false }),
      mid: p.features.mid_price,
      micro: p.features.microprice,
      probUp: p.direction_prob_up,
      probDown: p.direction_prob_down,
      spread: p.features.spread,
    }));
  }, [history]);

  if (data.length < 2) {
    return (
      <div className="flex items-center justify-center h-48 text-muted text-sm font-mono">
        collecting data…
      </div>
    );
  }

  const prices = data.flatMap((d) => [d.mid, d.micro]);
  const minP = Math.min(...prices) - 2;
  const maxP = Math.max(...prices) + 2;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <ComposedChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
        <defs>
          <linearGradient id="bullGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#3fb950" stopOpacity={0.15} />
            <stop offset="95%" stopColor="#3fb950" stopOpacity={0} />
          </linearGradient>
        </defs>

        <XAxis
          dataKey="t"
          tick={{ fontSize: 9, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false}
          axisLine={false}
          interval={Math.floor(data.length / 5)}
        />
        <YAxis
          domain={[minP, maxP]}
          tick={{ fontSize: 9, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false}
          axisLine={false}
          width={60}
          tickFormatter={(v) => v.toFixed(0)}
        />
        <Tooltip
          contentStyle={{
            background: "#161b22",
            border: "1px solid #21262d",
            fontSize: 10,
            fontFamily: "monospace",
          }}
          formatter={(v: number, name: string) => {
            if (name === "mid") return [v.toFixed(2), "Mid"];
            if (name === "micro") return [v.toFixed(2), "Microprice"];
            return [v, name];
          }}
          labelFormatter={(l) => `time: ${l}`}
        />

        {/* Mid price area fill */}
        <Area
          type="monotone"
          dataKey="mid"
          stroke="transparent"
          fill="url(#bullGrad)"
          isAnimationActive={false}
        />

        {/* Mid price line */}
        <Line
          type="monotone"
          dataKey="mid"
          stroke="#58a6ff"
          strokeWidth={1.5}
          dot={false}
          isAnimationActive={false}
        />

        {/* Microprice overlay */}
        <Line
          type="monotone"
          dataKey="micro"
          stroke="#e3b341"
          strokeWidth={1}
          strokeDasharray="3 2"
          dot={false}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
