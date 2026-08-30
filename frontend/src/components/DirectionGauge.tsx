"use client";
import { useMemo } from "react";
import clsx from "clsx";
import type { InferencePrediction, TradingSignal } from "@/types/trading";

interface Props {
  prediction: InferencePrediction | null;
}

const SIGNAL_STYLE: Record<TradingSignal, { border: string; text: string; bg: string; label: string }> = {
  LONG:  { border: "border-bull",  text: "text-bull",  bg: "bg-bull/10",  label: "▲ LONG"  },
  SHORT: { border: "border-bear",  text: "text-bear",  bg: "bg-bear/10",  label: "▼ SHORT" },
  FLAT:  { border: "border-muted", text: "text-muted", bg: "bg-muted/10", label: "— FLAT"  },
};

export function DirectionGauge({ prediction }: Props) {
  // Use EMA-smoothed probability for stable display
  const ema = prediction?.ema_prob_up ?? 0.5;
  const signal = prediction?.signal ?? "FLAT";
  const strength = prediction?.signal_strength ?? 0;
  const moveBps = prediction?.predicted_move_bps ?? 0;
  const style = SIGNAL_STYLE[signal];

  // Semicircle: 0 deg = full short, 180 deg = full long
  const angle = useMemo(() => ema * 180, [ema]);
  const r = 68;
  const cx = 90;
  const cy = 90;
  const rad = (angle * Math.PI) / 180;
  const endX = cx + r * Math.cos(Math.PI - rad);
  const endY = cy - r * Math.sin(rad);
  const largeArc = angle > 90 ? 1 : 0;
  const arcColor = signal === "LONG" ? "#3fb950" : signal === "SHORT" ? "#f85149" : "#8b949e";

  return (
    <div className="flex flex-col items-center gap-3">
      {/* Gauge */}
      <svg width="180" height="100" viewBox="0 0 180 100">
        {/* Track */}
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none" stroke="#21262d" strokeWidth="12" strokeLinecap="round"
        />
        {/* Threshold zones */}
        <text x="14" y="96" fontSize="8" fill="#f85149" fontFamily="monospace">SHORT</text>
        <text x="130" y="96" fontSize="8" fill="#3fb950" fontFamily="monospace">LONG</text>
        <text x="82" y="20" fontSize="8" fill="#8b949e" fontFamily="monospace">FLAT</text>
        {/* Fill arc */}
        {angle > 1 && (
          <path
            d={`M ${cx - r} ${cy} A ${r} ${r} 0 ${largeArc} 1 ${endX} ${endY}`}
            fill="none" stroke={arcColor} strokeWidth="12" strokeLinecap="round"
          />
        )}
        {/* Needle */}
        <line
          x1={cx} y1={cy}
          x2={cx + (r - 10) * Math.cos(Math.PI - rad)}
          y2={cy - (r - 10) * Math.sin(rad)}
          stroke="#c9d1d9" strokeWidth="2" strokeLinecap="round"
        />
        <circle cx={cx} cy={cy} r="4" fill="#c9d1d9" />
      </svg>

      {/* Signal chip */}
      <div className={clsx(
        "rounded-lg border-2 px-6 py-2 text-center",
        style.border, style.bg
      )}>
        <p className={clsx("text-2xl font-mono font-bold tracking-wider", style.text)}>
          {style.label}
        </p>
        <p className="text-xs text-muted font-mono mt-0.5">
          strength {(strength * 100).toFixed(1)}%
        </p>
      </div>

      {/* Prob bars */}
      <div className="grid grid-cols-2 gap-2 w-full text-xs font-mono">
        <div className="flex flex-col items-center rounded bg-surface border border-border p-2">
          <span className="text-muted">P(UP) raw</span>
          <span className="text-bull font-bold">{((prediction?.direction_prob_up ?? 0.5) * 100).toFixed(1)}%</span>
        </div>
        <div className="flex flex-col items-center rounded bg-surface border border-border p-2">
          <span className="text-muted">P(UP) EMA</span>
          <span className={clsx("font-bold", style.text)}>{(ema * 100).toFixed(1)}%</span>
        </div>
      </div>

      <p className="text-xs font-mono text-muted">
        predicted move&nbsp;
        <span className={moveBps >= 0 ? "text-bull" : "text-bear"}>
          {moveBps >= 0 ? "+" : ""}{moveBps.toFixed(2)} bps
        </span>
      </p>
    </div>
  );
}
