"use client";
import { useCallback, useState } from "react";
import { useWebSocket } from "@/hooks/useWebSocket";
import { DirectionGauge } from "@/components/DirectionGauge";
import { LatencyPanel } from "@/components/LatencyPanel";
import { MicroPriceChart } from "@/components/MicroPriceChart";
import { OrderBookDepth } from "@/components/OrderBookDepth";
import { OFIFeatureTable } from "@/components/OFIFeatureTable";
import { StatusBadge } from "@/components/StatusBadge";
import { SignalHistory } from "@/components/SignalHistory";
import { WS_BASE } from "@/lib/ws";
import type { InferencePrediction, LatencyTelemetry, TradingSignal } from "@/types/trading";
import clsx from "clsx";

const MAX_HISTORY = 300;

function Panel({ title, children, className }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={clsx("rounded-lg border border-border bg-panel p-4 flex flex-col gap-3", className)}>
      <h2 className="text-xs font-mono font-semibold text-muted uppercase tracking-widest">{title}</h2>
      {children}
    </div>
  );
}

const SIGNAL_COLOR: Record<TradingSignal, string> = {
  LONG: "text-bull bg-bull/10 border-bull/30",
  SHORT: "text-bear bg-bear/10 border-bear/30",
  FLAT: "text-muted bg-muted/10 border-muted/30",
};

export default function Dashboard() {
  const [latest, setLatest] = useState<InferencePrediction | null>(null);
  const [predHistory, setPredHistory] = useState<InferencePrediction[]>([]);
  const [latestTelem, setLatestTelem] = useState<LatencyTelemetry | null>(null);
  const [telemHistory, setTelemHistory] = useState<LatencyTelemetry[]>([]);
  const [tickCount, setTickCount] = useState(0);

  const handlePred = useCallback((data: InferencePrediction) => {
    setLatest(data);
    setPredHistory((prev) => {
      const next = [...prev, data];
      return next.length > MAX_HISTORY ? next.slice(-MAX_HISTORY) : next;
    });
    setTickCount((n) => n + 1);
  }, []);

  const handleTelem = useCallback((data: LatencyTelemetry) => {
    setLatestTelem(data);
    setTelemHistory((prev) => {
      const next = [...prev, data];
      return next.length > MAX_HISTORY ? next.slice(-MAX_HISTORY) : next;
    });
  }, []);

  const predStatus = useWebSocket<InferencePrediction>({ url: `${WS_BASE}/ws/predictions`, onMessage: handlePred });
  const telemStatus = useWebSocket<LatencyTelemetry>({ url: `${WS_BASE}/ws/telemetry`, onMessage: handleTelem });
  const overallStatus = predStatus === "live" && telemStatus === "live" ? "live" : predStatus;

  const signal = latest?.signal ?? "FLAT";

  return (
    <div className="min-h-screen bg-surface p-4 space-y-3">
      {/* Header */}
      <header className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-2 h-6 bg-accent rounded-sm" />
          <div>
            <h1 className="text-sm font-mono font-bold text-[#e6edf3] tracking-tight">
              HFT Order Flow Imbalance Predictor
            </h1>
            <p className="text-xs text-muted font-mono">
              BTC-USD · 200 Hz LOB feed · {tickCount.toLocaleString("en-US")} inferences
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {/* Active signal chip */}
          {latest && (
            <span className={clsx(
              "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-mono font-bold",
              SIGNAL_COLOR[signal]
            )}>
              {signal === "LONG" ? "▲" : signal === "SHORT" ? "▼" : "—"} {signal}
              &nbsp;·&nbsp;{(latest.ema_prob_up * 100).toFixed(1)}% EMA
            </span>
          )}
          <span className="text-xs font-mono text-muted">
            {latest ? `$${latest.features.mid_price.toLocaleString("en-US", { minimumFractionDigits: 2 })}` : "—"}
          </span>
          <StatusBadge status={overallStatus} />
        </div>
      </header>

      {/* Row 1: price chart + direction gauge */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 lg:col-span-8">
          <Panel title="Mid Price & Microprice">
            <MicroPriceChart history={predHistory} />
            <div className="flex gap-4 text-xs font-mono text-muted">
              <span className="flex items-center gap-1.5"><span className="inline-block w-4 h-0.5 bg-accent" /> Mid Price</span>
              <span className="flex items-center gap-1.5"><span className="inline-block w-4 h-0.5 bg-[#e3b341]" /> Microprice</span>
            </div>
          </Panel>
        </div>
        <div className="col-span-12 lg:col-span-4">
          <Panel title="Trading Signal & Direction Probability">
            <DirectionGauge prediction={latest} />
          </Panel>
        </div>
      </div>

      {/* Row 2: EMA signal history */}
      <Panel title="EMA P(up) Signal — LONG >57% · SHORT <43% · FLAT zone between thresholds">
        <SignalHistory history={predHistory} />
        <p className="text-xs text-muted font-mono">
          Blue = EMA-smoothed · Faint = raw tick · Dashed lines = decision thresholds
        </p>
      </Panel>

      {/* Row 3: order book + features + latency */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 lg:col-span-4">
          <Panel title="Order Book Depth">
            <OrderBookDepth history={predHistory} />
          </Panel>
        </div>
        <div className="col-span-12 lg:col-span-4">
          <Panel title="Live Feature Vector (EMA-smoothed)">
            <OFIFeatureTable features={latest?.features ?? null} />
          </Panel>
        </div>
        <div className="col-span-12 lg:col-span-4">
          <Panel title="System Latency Telemetry">
            <LatencyPanel telemetry={latestTelem} history={telemHistory} />
          </Panel>
        </div>
      </div>

      <footer className="text-center text-xs text-muted font-mono">
        LSTM + Attention (pre-trained on synthetic microstructure) · Polars feature engine · FastAPI · Next.js 15
      </footer>
    </div>
  );
}
