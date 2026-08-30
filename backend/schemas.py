from enum import Enum
from pydantic import BaseModel
from typing import List


class LOBLevel(BaseModel):
    price: float
    quantity: float


class LOBSnapshot(BaseModel):
    timestamp: int
    symbol: str
    bids: List[LOBLevel]
    asks: List[LOBLevel]
    last_trade_price: float
    last_trade_qty: float


class OFIFeatures(BaseModel):
    ofi: float
    vwap_bid: float
    vwap_ask: float
    mid_price: float
    spread: float
    book_imbalance: float
    depth_imbalance: float
    trade_sign: float
    microprice: float


class TradingSignal(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class InferencePrediction(BaseModel):
    timestamp: int
    symbol: str
    direction_prob_up: float
    direction_prob_down: float
    ema_prob_up: float          # EMA-smoothed — use this for display
    predicted_move_bps: float
    confidence: float
    signal: TradingSignal
    signal_strength: float      # 0–1 normalised distance from threshold
    features: OFIFeatures
    inference_latency_us: float


class LatencyTelemetry(BaseModel):
    timestamp: int
    ingest_latency_us: float
    feature_latency_us: float
    inference_latency_us: float
    total_latency_us: float
    throughput_msgs_per_sec: float
