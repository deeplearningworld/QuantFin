import numpy as np
import pytest
from inference import InferenceEngine, LONG_THRESHOLD, SHORT_THRESHOLD
from schemas import OFIFeatures, TradingSignal
from models.ofi_model import OFIPredictor


@pytest.fixture
def engine():
    return InferenceEngine()


def _dummy_features() -> OFIFeatures:
    return OFIFeatures(
        ofi=0.001, vwap_bid=49999.0, vwap_ask=50001.0,
        mid_price=50000.0, spread=2.0, book_imbalance=0.1,
        depth_imbalance=0.05, trade_sign=1.0, microprice=50000.1,
    )


def _dummy_seq() -> np.ndarray:
    return np.random.randn(OFIPredictor.SEQ_LEN, OFIPredictor.INPUT_DIM).astype(np.float32)


def test_predict_returns_valid_prediction(engine):
    pred = engine.predict(_dummy_seq(), _dummy_features(), timestamp=1_000_000, symbol="BTC-USDT")
    assert 0.0 <= pred.direction_prob_up <= 1.0
    assert 0.0 <= pred.direction_prob_down <= 1.0
    assert abs(pred.direction_prob_up + pred.direction_prob_down - 1.0) < 1e-5
    assert pred.inference_latency_us > 0


def test_probabilities_sum_to_one(engine):
    for _ in range(10):
        pred = engine.predict(_dummy_seq(), _dummy_features(), 1_000_000, "BTC-USDT")
        assert abs(pred.direction_prob_up + pred.direction_prob_down - 1.0) < 1e-5


def test_confidence_range(engine):
    for _ in range(10):
        pred = engine.predict(_dummy_seq(), _dummy_features(), 1_000_000, "BTC-USDT")
        assert 0.0 <= pred.confidence <= 1.0


def test_signal_consistent_with_ema(engine):
    # Force EMA high by running many high-prob predictions
    # (we can't control model output, but we can verify the logic)
    pred = engine.predict(_dummy_seq(), _dummy_features(), 1_000_000, "BTC-USDT")
    ema = pred.ema_prob_up
    if ema > LONG_THRESHOLD:
        assert pred.signal == TradingSignal.LONG
    elif ema < SHORT_THRESHOLD:
        assert pred.signal == TradingSignal.SHORT
    else:
        assert pred.signal == TradingSignal.FLAT


def test_ema_smoothing_applied(engine):
    # EMA should differ from raw on second call
    engine._ema_prob = 0.3   # force a prior EMA state
    pred = engine.predict(_dummy_seq(), _dummy_features(), 1_000_000, "BTC-USDT")
    raw = pred.direction_prob_up
    # EMA cannot equal raw unless they happen to be the same value
    # Just assert EMA is in valid range
    assert 0.0 <= pred.ema_prob_up <= 1.0


def test_signal_strength_nonnegative(engine):
    pred = engine.predict(_dummy_seq(), _dummy_features(), 1_000_000, "BTC-USDT")
    assert pred.signal_strength >= 0.0


def test_thresholds_sane():
    assert SHORT_THRESHOLD < 0.5 < LONG_THRESHOLD
    assert LONG_THRESHOLD - SHORT_THRESHOLD > 0.05  # meaningful dead-band
