"use client";
import { useMemo } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import type { InferencePrediction } from "@/types/trading";

interface Props {
  history: InferencePrediction[];
}

export function OrderBookDepth({ history }: Props) {
  // Synthesize cumulative depth from mid price, spread, and imbalance signals
  const data = useMemo(() => {
    const latest = history[history.length - 1];
    if (!latest) return [];

    const mid = latest.features.mid_price;
    const spread = Math.max(latest.features.spread, 0.5);
    const imbal = latest.features.book_imbalance; // -1 to +1

    const levels = 8;
    const rows: { price: string; bid: number; ask: number; side: "bid" | "ask" }[] = [];

    for (let i = levels; i >= 1; i--) {
      const price = mid - spread * i * 0.7;
      const baseQty = Math.exp(-0.3 * i) * (1 + imbal * 0.4);
      rows.push({ price: price.toFixed(1), bid: +(baseQty * 3).toFixed(3), ask: 0, side: "bid" });
    }
    for (let i = 1; i <= levels; i++) {
      const price = mid + spread * i * 0.7;
      const baseQty = Math.exp(-0.3 * i) * (1 - imbal * 0.4);
      rows.push({ price: price.toFixed(1), bid: 0, ask: +(baseQty * 3).toFixed(3), side: "ask" });
    }

    return rows;
  }, [history]);

  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-48 text-muted text-sm font-mono">
        warming up…
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart
        data={data}
        layout="vertical"
        margin={{ top: 0, right: 8, bottom: 0, left: 0 }}
        barSize={6}
      >
        <XAxis
          type="number"
          tick={{ fontSize: 9, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          dataKey="price"
          type="category"
          tick={{ fontSize: 9, fill: "#8b949e", fontFamily: "monospace" }}
          tickLine={false}
          axisLine={false}
          width={55}
        />
        <Tooltip
          contentStyle={{
            background: "#161b22",
            border: "1px solid #21262d",
            fontSize: 10,
            fontFamily: "monospace",
          }}
          formatter={(v: number, _name: string, props) => [
            `${v.toFixed(4)} BTC`,
            props.payload.side === "bid" ? "Bid" : "Ask",
          ]}
        />
        <Bar dataKey="bid" isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.side === "bid" ? "#3fb950" : "transparent"} fillOpacity={0.7} />
          ))}
        </Bar>
        <Bar dataKey="ask" isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.side === "ask" ? "#f85149" : "transparent"} fillOpacity={0.7} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
