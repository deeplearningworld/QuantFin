export interface OFIFeatures {
  ofi: number;
  vwap_bid: number;
  vwap_ask: number;
  mid_price: number;
  spread: number;
  book_imbalance: number;
  depth_imbalance: number;
  trade_sign: number;
  microprice: number;
}

export type TradingSignal = "LONG" | "SHORT" | "FLAT";

export interface InferencePrediction {
  timestamp: number;
  symbol: string;
  direction_prob_up: number;
  direction_prob_down: number;
  ema_prob_up: number;
  predicted_move_bps: number;
  confidence: number;
  signal: TradingSignal;
  signal_strength: number;
  features: OFIFeatures;
  inference_latency_us: number;
}

export interface LatencyTelemetry {
  timestamp: number;
  ingest_latency_us: number;
  feature_latency_us: number;
  inference_latency_us: number;
  total_latency_us: number;
  throughput_msgs_per_sec: number;
}

export type ConnectionStatus = "connecting" | "live" | "disconnected";
