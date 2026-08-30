"use client";
import type { OFIFeatures } from "@/types/trading";

interface Props {
  features: OFIFeatures | null;
}

function Row({ label, value, highlight }: { label: string; value: string; highlight?: "bull" | "bear" }) {
  return (
    <tr className="border-b border-border last:border-0">
      <td className="py-1 pr-3 text-muted text-xs font-mono whitespace-nowrap">{label}</td>
      <td
        className={`py-1 text-xs font-mono font-medium text-right ${
          highlight === "bull" ? "text-bull" : highlight === "bear" ? "text-bear" : "text-[#c9d1d9]"
        }`}
      >
        {value}
      </td>
    </tr>
  );
}

export function OFIFeatureTable({ features }: Props) {
  if (!features) return <p className="text-muted text-xs font-mono">warming up…</p>;

  const ofiSign = features.ofi > 0 ? "bull" : features.ofi < 0 ? "bear" : undefined;
  const imbalSign = features.book_imbalance > 0 ? "bull" : features.book_imbalance < 0 ? "bear" : undefined;

  return (
    <table className="w-full">
      <tbody>
        <Row label="OFI" value={features.ofi.toFixed(4)} highlight={ofiSign} />
        <Row label="Mid Price" value={features.mid_price.toFixed(2)} />
        <Row label="Microprice" value={features.microprice.toFixed(2)} />
        <Row label="Spread" value={features.spread.toFixed(2)} />
        <Row label="VWAP Bid" value={features.vwap_bid.toFixed(2)} />
        <Row label="VWAP Ask" value={features.vwap_ask.toFixed(2)} />
        <Row
          label="Book Imbal."
          value={(features.book_imbalance * 100).toFixed(2) + "%"}
          highlight={imbalSign}
        />
        <Row
          label="Depth Imbal."
          value={(features.depth_imbalance * 100).toFixed(2) + "%"}
          highlight={features.depth_imbalance > 0 ? "bull" : "bear"}
        />
        <Row
          label="Trade Sign"
          value={features.trade_sign > 0 ? "+1 (buy)" : features.trade_sign < 0 ? "-1 (sell)" : "0"}
          highlight={features.trade_sign > 0 ? "bull" : features.trade_sign < 0 ? "bear" : undefined}
        />
      </tbody>
    </table>
  );
}
