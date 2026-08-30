"use client";
import clsx from "clsx";
import type { ConnectionStatus } from "@/types/trading";

export function StatusBadge({ status }: { status: ConnectionStatus }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-mono font-medium",
        status === "live" && "bg-bull/10 text-bull",
        status === "connecting" && "bg-yellow-500/10 text-yellow-400",
        status === "disconnected" && "bg-bear/10 text-bear"
      )}
    >
      <span
        className={clsx(
          "h-1.5 w-1.5 rounded-full",
          status === "live" && "bg-bull animate-pulse",
          status === "connecting" && "bg-yellow-400 animate-pulse",
          status === "disconnected" && "bg-bear"
        )}
      />
      {status}
    </span>
  );
}
