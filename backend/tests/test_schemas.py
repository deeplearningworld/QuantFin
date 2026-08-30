import pytest
from pydantic import ValidationError
from schemas import (
    LOBLevel, LOBSnapshot, OFIFeatures, InferencePrediction, TradingSignal, LatencyTelemetry
)


def test_lob_level_valid():
    lvl = LOBLevel(price=50000.0, quantity=0.5)
    assert lvl.price == 50000.0


def test_lob_snapshot_valid():
    bids = [LOBLevel(price=49999.0, quantity=0.5)]
    asks = [LOBLevel(price=50001.0, quantity=0.5)]
    snap = LOBSnapshot(
        timestamp=1_000_000,
        symbol="BTC-USDT",
        bids=bids,
        asks=asks,
        last_trade_price=50000.0,
        last_trade_qty=0.1,
    )
    assert snap.symbol == "BTC-USDT"


def test_lob_snapshot_roundtrip_json():
    bids = [LOBLevel(price=49999.0, quantity=0.5)]
    asks = [LOBLevel(price=50001.0, quantity=0.5)]
    snap = LOBSnapshot(
        timestamp=1_000_000, symbol="BTC-USDT",
        bids=bids, asks=asks,
        last_trade_price=50000.0, last_trade_qty=0.1,
    )
    restored = LOBSnapshot.model_validate_json(snap.model_dump_json())
    assert restored.symbol == snap.symbol
    assert restored.timestamp == snap.timestamp


def test_trading_signal_enum():
    assert TradingSignal.LONG == "LONG"
    assert TradingSignal.SHORT == "SHORT"
    assert TradingSignal.FLAT == "FLAT"


def test_inference_prediction_valid():
    features = OFIFeatures(
        ofi=0.001, vwap_bid=49999.0, vwap_ask=50001.0,
        mid_price=50000.0, spread=2.0, book_imbalance=0.1,
        depth_imbalance=0.05, trade_sign=1.0, microprice=50000.1,
    )
    pred = InferencePrediction(
        timestamp=1_000_000, symbol="BTC-USDT",
        direction_prob_up=0.65, direction_prob_down=0.35,
        ema_prob_up=0.60, predicted_move_bps=1.2,
        confidence=0.20, signal=TradingSignal.LONG,
        signal_strength=0.43, features=features,
        inference_latency_us=412.3,
    )
    assert pred.signal == "LONG"


def test_latency_telemetry_valid():
    t = LatencyTelemetry(
        timestamp=1_000_000,
        ingest_latency_us=38.0,
        feature_latency_us=22.0,
        inference_latency_us=412.0,
        total_latency_us=472.0,
        throughput_msgs_per_sec=195.0,
    )
    assert t.total_latency_us == 472.0
